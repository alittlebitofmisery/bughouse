"""Turn two-board game logs (BH_LOG_DIR, rows with pfen) into one-mind training data.

For every logged position it stores both boards, hands, clocks, the next move
made on each board, the team result and, where known, the engine's score.
Moves are recovered from consecutive positions on the same board.

  python3 train/onemind_data.py --data /tmp/games --out /tmp/om/a.npz [--labels /tmp/labelled]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyffish as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board  # noqa: E402
from bughouse_bot.onemind import HAND, START_CLOCK_MS, move_index, parse_fen  # noqa: E402

LABELS = None


def init(labels):
    global LABELS
    LABELS = labels


def board_of(row) -> int:
    """Team 0 is White on board 0 and Black on board 1."""
    white = board.side_to_move(row["fen"]) == "w"
    return 0 if (row["team"] == 0) == white else 1


def find_move(before: str, after: str) -> str | None:
    """The move between two consecutive positions on a board, read off the pieces that changed."""
    a, b = board._board_map(before), board._board_map(after)
    white = board.side_to_move(before) == "w"
    landed = [sq for sq, pc in b.items() if a.get(sq) != pc and pc[0].isupper() == white]
    left = [sq for sq, pc in a.items() if sq not in b and pc[0].isupper() == white]
    if len(landed) == 2:                              # castling: the king's move
        landed = [sq for sq in landed if b[sq] in "Kk"]
        left = [sq for sq in left if a[sq] in "Kk"]
    if len(landed) != 1 or len(left) > 1:
        return None
    if not left:
        return b[landed[0]][0].upper() + "@" + landed[0]
    promo = "q" if a[left[0]] in "Pp" and b[landed[0]][0] not in "Pp" else ""
    return left[0] + landed[0] + promo


def mating_move(fen: str) -> str | None:
    for m in board.legal_moves(fen):
        if sf.gives_check(board.VARIANT, fen, [m]) and not board.legal_moves(board.play(fen, m)):
            return m
    return None


def win_chance(row):
    if row.get("mate") is not None:
        return 1.0 if row["mate"] > 0 else 0.0
    if row.get("cp") is not None:
        return 1 / (1 + 10 ** (-row["cp"] / 400))
    return None


def add_other_board(rows) -> bool:
    """Older logs lack pfen: rebuild it by replaying both boards. False if the replay does not match the log."""
    bs = [board_of(r) for r in rows]
    first = [next((r["fen"] for r, b in zip(rows, bs) if b == c), None) for c in (0, 1)]
    if None in first:
        return False
    place, tail, hand = [], [], []
    for f in first:
        place.append(f.split("[")[0]); tail.append(f.split("]")[1]); hand.append(Counter())
    after: list = [None] * len(rows)
    nxt = [None, None]
    for i in range(len(rows) - 1, -1, -1):
        after[i], nxt[bs[i]] = nxt[bs[i]], rows[i]["fen"]
    for i, (r, b, f2) in enumerate(zip(rows, bs, after)):
        if Counter(board.holdings(r["fen"])) != hand[b]:
            return False
        o = 1 - b
        r["pfen"] = place[o] + "[" + "".join(sorted(hand[o].elements())) + "]" + tail[o]
        if f2 is None:                 # last move on this board: what it led to is not logged, so stop here
            del rows[i + 1:]
            return True
        mv = find_move(r["fen"], f2)
        if mv is None:
            return False
        if "@" in mv:
            hand[b][mv[0] if board.side_to_move(r["fen"]) == "w" else mv[0].lower()] -= 1
            hand[b] += Counter()
        cap = board.captured_piece(r["fen"], mv)
        if cap:
            hand[o][cap] += 1
        place[b], tail[b] = f2.split("[")[0], f2.split("]")[1]
    return True


def think_class(r) -> int:
    """How long a logged decision took: 0 instant, 1 normal, 2 long, 3 sit (against 1/35 of the clock)."""
    if r["kind"] == "sit":
        return 3
    me = r["clk"][board_of(r)][0 if board.side_to_move(r["fen"]) == "w" else 1]
    if r["spent"] <= 150:
        return 0
    return 2 if r["spent"] > 2 * me / 35 else 1


def timed_game(rows):
    """Logs with real clocks: every row holds what the player saw when it decided, all four clocks,
    the move and the time spent (or a sit)."""
    keys = ("sq", "hand", "castle", "clock", "white", "move", "evalp", "result", "mover", "think")
    out = {k: [] for k in keys}
    done = [[r for r in rows if board_of(r) == b and r["kind"] == "move"] for b in (0, 1)]
    for r in rows:
        b = board_of(r)
        legal = board.legal_moves(r["fen"])
        if not legal:                                 # nothing to decide
            continue
        fens = [r["fen"], r["pfen"]] if b == 0 else [r["pfen"], r["fen"]]
        parsed = [parse_fen(f) for f in fens]
        mv = [-1, -1]
        for c in (0, 1):
            if c == b:
                m = r["move"]
            else:                                     # the next move to land on the other board
                m = next((x["move"] for x in done[c] if x["t"] > r["d"] and x["fen"].split("[")[0] == fens[c].split("[")[0]), None)
            if m is None:
                continue
            if "@" in m and parsed[c][1][HAND.index(m[0].upper()) + (0 if parsed[c][3] else 5)] == 0:
                continue
            mv[c] = move_index(m)
        ev, th, wc = [-1.0, -1.0], [-1, -1], win_chance(r)
        if wc is not None:
            ev[b] = wc if parsed[b][3] else 1 - wc
        th[b] = think_class(r)
        for k, v in zip(keys, ([p[0] for p in parsed], [p[1] for p in parsed], [p[2] for p in parsed], r["clk"],
                               [p[3] for p in parsed], mv, ev, r["result"] if r["team"] == 0 else 1 - r["result"], b, th)):
            out[k].append(v)
    if not out["sq"]:
        return None
    ty = dict(sq=np.int8, hand=np.int8, castle=np.int8, clock=np.float32, white=np.int8, move=np.int16,
              evalp=np.float32, result=np.float32, mover=np.int8, think=np.int8)
    n = len(out["sq"])
    return {k: np.array(v, ty[k]) for k, v in out.items()}, sum(r["kind"] == "move" for r in rows), n


def game(path):
    with open(path) as f:
        rows = [json.loads(x) for x in f]
    if rows and "clk" in rows[0]:
        return timed_game(rows)
    if not rows or ("pfen" not in rows[0] and not add_other_board(rows)):
        return None
    if LABELS:
        lp = os.path.join(LABELS, os.path.basename(path))
        if os.path.exists(lp):
            with open(lp) as f:
                lab = {(r["fen"], r["t"]): r for r in map(json.loads, f)}
            for r in rows:
                k = lab.get((r["fen"], r["t"]))
                if k:
                    r["cp"], r["mate"] = k["cp"], k["mate"]
    n = len(rows)
    bs = [board_of(r) for r in rows]
    nxt = [None, None]                 # row index of the next move on each board
    moves: list[str | None] = [None] * n
    follow = [[-1, -1] for _ in range(n)]
    for i in range(n - 1, -1, -1):
        b, r = bs[i], rows[i]
        if nxt[b] is not None:
            moves[i] = find_move(r["fen"], rows[nxt[b]]["fen"])
        elif i == n - 1 and r["result"] == 1.0:      # the last move of a won game: the mate, if there is one
            moves[i] = mating_move(r["fen"])
        nxt[b] = i
        for c in (0, 1):
            follow[i][c] = nxt[c] if nxt[c] is not None else -1
    out = {k: [] for k in ("sq", "hand", "castle", "clock", "white", "move", "evalp", "result", "mover")}
    used = np.zeros((2, 2))
    start = [0.0, 0.0]
    for i, r in enumerate(rows):
        b = bs[i]
        fens = [r["fen"], r["pfen"]] if b == 0 else [r["pfen"], r["fen"]]
        now = max(r["t"] - 1000.0, start[b])         # when the move was decided
        parsed = [parse_fen(f) for f in fens]
        clk = START_CLOCK_MS - used
        for c in (0, 1):
            clk[c][0 if parsed[c][3] else 1] -= max(0.0, now - start[c])
        mv = [-1, -1]
        for c in (0, 1):
            j = follow[i][c]
            m = moves[j] if j >= 0 else None
            if m is None:
                continue
            if "@" in m and parsed[c][1][HAND.index(m[0].upper()) + (0 if parsed[c][3] else 5)] == 0:
                continue                              # drops a piece that has not arrived yet
            mv[c] = move_index(m)
        ev = [-1.0, -1.0]                             # White's win chance on each board, by the engine
        wc = win_chance(r)
        if wc is not None:
            ev[b] = wc if parsed[b][3] else 1 - wc
        out["sq"].append([p[0] for p in parsed])
        out["hand"].append([p[1] for p in parsed])
        out["castle"].append([p[2] for p in parsed])
        out["white"].append([p[3] for p in parsed])
        out["clock"].append(clk)
        out["move"].append(mv)
        out["evalp"].append(ev)
        out["result"].append(r["result"] if r["team"] == 0 else 1 - r["result"])
        out["mover"].append(b)
        side = 0 if parsed[b][3] else 1
        used[b][side] += r["t"] - start[b]
        start[b] = r["t"]
    ty = dict(sq=np.int8, hand=np.int8, castle=np.int8, clock=np.float32, white=np.int8, move=np.int16,
              evalp=np.float32, result=np.float32, mover=np.int8)
    known = sum(m is not None for m in moves)
    return {k: np.array(v, ty[k]) for k, v in out.items()}, known, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default=None, help="label_positions.py output for the same games")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    files = []
    for f in sorted(glob.glob(os.path.join(a.data, "*.jsonl"))):
        # Same bot on both teams: game_SEED_0 and game_SEED_1 are the same game move for move. Keep one.
        if f.endswith("_1.jsonl") and f[:-8] + "_0.jsonl" == (files[-1] if files else None):
            continue
        files.append(f)
    parts, gid, stats = [], [], Counter()
    with Pool(a.procs, initializer=init, initargs=(a.labels,)) as pool:
        for i, res in enumerate(pool.imap(game, files, chunksize=16)):
            if res is None:
                continue
            d, known, n = res
            parts.append(d)
            # game_SEED_0 and game_SEED_1 share an opening (and can be the same game): one group
            gid.append(np.full(n, int(os.path.basename(files[i]).split("_")[1]), np.int32))
            stats.update(games=1, rows=n, moves=known)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data["game"] = np.concatenate(gid)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **data)
    print(dict(stats), {k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    main()
