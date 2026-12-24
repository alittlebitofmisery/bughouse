"""Checks the C++ game player against the Python version: rules, single searches and whole games.

  python3 tests/test_cpp.py [--net models/onemind_clock.pt]
"""
import argparse
import ctypes as C
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "cpp"), os.path.join(ROOT, "sim")]
import pyffish as sf  # noqa: E402
import engine as E  # noqa: E402
import match  # noqa: E402
from bughouse_bot import board, timed  # noqa: E402
from bughouse_bot.onemind import FLIP, move_index  # noqa: E402
from bughouse_bot.planner import Clocks  # noqa: E402

lib = E.library()


def c_legal(fen):
    s = C.create_string_buffer(8192)
    lib.bh_legal(fen.encode(), s)
    return s.value.decode().split()


def core(fen):
    """A FEN without the counters, pieces in hand in a fixed order."""
    a, h = fen.split("[")
    h, rest = h.split("]")
    return a, "".join(sorted(h)), rest.split()[:3]


def random_game(rng, plies):
    """Yields positions of a random two-board game, captures passed across."""
    f = [board.START, board.START]
    for i in range(plies):
        b = i % 2 if rng.random() < 0.8 else rng.randrange(2)
        ms = board.legal_moves(f[b])
        yield f, b, ms
        if not ms:
            return
        caps = [m for m in ms if board.captured_piece(f[b], m)]
        m = rng.choice(caps if caps and rng.random() < 0.3 else ms)
        cap = board.captured_piece(f[b], m)
        f = list(f)
        f[b] = board.play(f[b], m)
        if cap:
            f[1 - b] = board.add_to_hand(f[1 - b], cap)


def test_rules(games=60):
    rng, n, kinds = random.Random(5), 0, dict(check=0, castle=0, ep=0, promo=0, drop=0, mate=0, promoted=0)
    out = C.create_string_buffer(1024)
    for _ in range(games):
        for f, b, ms in random_game(rng, 160):
            fen = f[b]
            mine = c_legal(fen)
            assert sorted(mine) == sorted(ms), (fen, set(mine) ^ set(ms))
            n += 1
            kinds["promoted"] += "~" in fen
            kinds["mate"] += not ms
            special = [m for m in ms if len(m) == 5 or (m[:2] in ("e1", "e8") and abs(ord(m[0]) - ord(m[2])) == 2) or (fen.split("]")[1].split()[2] == m[2:4])]
            for m in rng.sample(ms, min(6, len(ms))) + special[:6]:
                after = board.play(fen, m)
                r = lib.bh_play(fen.encode(), m.encode(), out)
                assert core(out.value.decode()) == core(after), (fen, m, out.value, after)
                chk = sf.gives_check(board.VARIANT, fen, [m])
                cap = board.captured_piece(fen, m)
                assert r == ("pnbrq".index(cap.lower()) if cap else -1) + 10 * chk, (fen, m, r, cap, chk)
                assert lib.bh_index(fen.encode(), m.encode(), 0) == move_index(m)
                assert lib.bh_index(fen.encode(), m.encode(), 1) == FLIP[move_index(m)]
                kinds["check"] += chk; kinds["drop"] += "@" in m; kinds["promo"] += len(m) == 5
                kinds["castle"] += m in ("e1g1", "e1c1", "e8g8", "e8c8")
                kinds["ep"] += bool(cap) and board._board_map(fen).get(m[2:4]) is None
    assert all(kinds.values()), kinds
    print(f"rules: {n} positions agree {kinds}")


def c_search(net, fens, clk, b, cfg):
    h = C.c_void_p(lib.bh_one(fens[0].encode(), fens[1].encode(), E.ptr(np.array(clk, np.float64)), b, E.ptr(E.pack(E.TEAM, cfg))))
    sq, hand, castle, tm = (np.zeros(s, np.int8) for s in ((1, 2, 64), (1, 2, 10), (1, 2, 4), (1, 2)))
    clock, idx = np.zeros((1, 2, 2), np.float32), np.zeros(1024, np.int32)
    while True:
        k = lib.bh_one_ask(h, *map(E.ptr, (sq, hand, castle, tm, clock, idx)))
        with torch.no_grad():
            pol, v, _, th = net(*map(torch.from_numpy, (sq, hand, castle, clock, tm)))
        lo = np.ascontiguousarray(pol.numpy().reshape(-1)[idx[:k]])
        if not lib.bh_one_tell(h, E.ptr(lo), C.c_float(float(v[0])), E.ptr(np.ascontiguousarray(torch.softmax(th[0], -1).numpy()))):
            break
    s, kind = C.create_string_buffer(65536), C.c_int()
    done = lib.bh_one_result(h, s, C.byref(kind))
    lib.bh_one_free(h)
    return {a: int(n) for a, n in (x.split(":") for x in s.value.decode().split())}, done, kind.value


def in_c_order(fn):
    """pyffish lists moves in another order; equal scores are settled by order, so use the C++ one."""
    def legal(fen):
        ms = c_legal(fen)
        assert set(ms) == set(fn(fen))
        return ms
    return legal


def test_search(net_path, n=40):
    from bughouse_bot import onemind_player
    net = onemind_player._net(net_path)
    rng, seen = random.Random(11), {}
    positions = []
    while len(positions) < n:
        ps = [(list(f), b) for f, b, ms in random_game(rng, 70) if ms]
        positions.append(rng.choice(ps))
    sims = 0
    for i, (fens, b) in enumerate(positions):
        clk = [[rng.choice((900, 4000, 15000, 60000)) * rng.uniform(0.5, 1) for _ in "wb"] for _ in "ab"]
        color = board.side_to_move(fens[b])
        k = 0 if color == "w" else 1
        cfg = {"net": net_path, "sims_per_s": 100, "sit": i % 3 != 0}
        p = timed.TimedOneMindPlayer((b, color), cfg)
        roots = []
        p.search.simulate = lambda root, *a, f=p.search.simulate: (roots.append(root), f(root, *a))
        kind, mv, spent = p.act(fens[b], Clocks(clk[b][k], clk[b][1 - k], clk[1 - b][1 - k], clk[1 - b][k]), None, fens[1 - b])
        got, done, how = c_search(net, fens, clk, b, dict(sims_per_s=100, sit=cfg["sit"]))
        assert done == len(roots), (i, done, len(roots))
        if roots:
            want = {m or "wait": int(x) for m, x in zip(roots[0].moves, roots[0].N)}
            assert got == want, (i, {m: (got[m], want[m]) for m in got if got[m] != want[m]})
        sims += done
        seen[kind if kind == "sit" else how] = seen.get(kind if kind == "sit" else how, 0) + 1
    print(f"search: {n} positions, {sims} looks, visit counts identical (0 instant, 1 normal, 2 long: {seen})")


def test_games(net_path, minutes=0.2, rate=40):
    """Whole games, net against itself: the Python match loop and the C++ one must play the same moves at the same times."""
    from bughouse_bot import onemind_player
    onemind_player._net(net_path)
    for uniform in (0, 1000):
        log = []
        match.UNIFORM_MS = uniform or None
        cls = onemind_player.OneMindPlayer if uniform else timed.TimedOneMindPlayer

        def act(self, fen, clocks, gap, partner, f=cls.act):
            r = f(self, fen, clocks, gap, partner)
            if board.legal_moves(fen):
                log.append((r[0], move_index(r[1]) if r[1] else -1, round(r[2], 1), round(clocks.me)))
            return r
        flags = {"onemind": {"net": net_path, "sims": 20} if uniform else {"net": net_path, "timed": True, "sims_per_s": rate}}
        keep, act0 = (match.BaselinePlayer, match.Engine), cls.act
        class NoEngine:
            def __init__(self, *_): pass
            def new_game(self): pass
            def close(self): pass
        # the "baseline" seats are filled by the same net: seat order as in play_game
        seats = iter([(0, "b"), (1, "w")])
        match.Engine = NoEngine
        match.BaselinePlayer = lambda eng: cls(next(seats), uniform, flags["onemind"]) if uniform else cls(next(seats), flags["onemind"])
        cls.act = act
        os.environ["BH_RANDOM_PLIES"] = "0"
        try:
            g = match.play_game((None, minutes, True, 1, flags))
        finally:
            (match.BaselinePlayer, match.Engine), cls.act = keep, act0
            match.UNIFORM_MS = None
        eng = E.Engine([E.Net(net_path, "cpu")], dict(games=1, minutes=minutes, random_plies=0, max_games=1, record=1),
                       [dict(sims=20, timed=not uniform, sims_per_s=rate)] * 2, threads=1)
        while eng.step():
            pass
        rows, done = eng.take()
        got = [("sit" if r["played"] < 0 else "move", int(r["played"]), round(float(r["spent"]), 1), round(float(r["clock"][r["mover"], 0 if r["white"][r["mover"]] else 1]))) for r in rows]
        diff = next((i for i, (a, b) in enumerate(zip(got, log)) if a[:2] != b[:2] or abs(a[2] - b[2]) > 0.2 or abs(a[3] - b[3]) > 1), None)
        # Python also asks a sitting partner once more when a capture gives mate; the game is over by then.
        assert diff is None and 0 <= len(log) - len(got) <= 1, (uniform, diff, len(got), len(log), got[diff or 0], log[diff or 0])
        assert (int(done[0]["plies"]), E.HOW[done[0]["how"]]) == (g["plies"], g["how"]), (done, g)
        assert abs(done[0]["ms"] / 1000 - g["sim_seconds"]) < 0.06
        print(f"whole game ({'1 s a move' if uniform else 'real clocks'}): {len(got)} decisions identical, {g['plies']} moves, ended by {g['how']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(ROOT, "models", "onemind_clock.pt"))
    a = ap.parse_args()
    test_rules()
    legal0 = board.legal_moves
    board.legal_moves = in_c_order(legal0)
    test_search(a.net)
    test_games(a.net)
