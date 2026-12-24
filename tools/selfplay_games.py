"""Self-play records (.npy, or .npy.gz) as whole games: every move in playing order with all four clocks.

  python3 tools/selfplay_games.py round_0001.npy --games 3 --out samples/

Records hold decisions, not moves: what the player saw, what it chose and how long it took. The time
follows from replaying them: a chosen move lands `spent` ms after its decision, and a sitting player decides
again when that time is up or a piece lands in hand. Records are in the order the decisions were made.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "cpp")]
from bughouse_bot import board  # noqa: E402
from bughouse_bot.onemind import move_index, parse_fen  # noqa: E402

GLYPH = " PNBRQKpnbrqk"
KIND = ("instant", "normal", "long", "sit")


def fen(r, b):
    rows = ["".join(GLYPH[p] for p in r["sq"][b][k * 8:k * 8 + 8]) for k in range(7, -1, -1)]
    for n in range(8, 0, -1):
        rows = [x.replace(" " * n, str(n)) for x in rows]
    hand = "".join("PNBRQpnbrq"[k] * int(n) for k, n in enumerate(r["hand"][b]))
    castle = "".join(c for c, x in zip("KQkq", r["castle"][b]) if x) or "-"
    return f"{'/'.join(rows)}[{hand}] {'w' if r['white'][b] else 'b'} {castle} - 0 1"


def same(r, b, f):
    sq, hand, castle, white = parse_fen(f)
    return (sq == r["sq"][b]).all() and (hand == r["hand"][b]).all() and white == r["white"][b]


def exact(ms, rate):
    """The time spent before it was rounded for storage. Equal times on both boards happen, and must stay equal."""
    k = 100 + round((ms - 100) * rate / 1000) * 1000 / rate
    return k if abs(k - ms) < 0.01 else ms


def pick(r, b, legal, later):
    """The legal move with this record's number. Promotions share one: see which piece appeared."""
    options = [m for m in legal if move_index(m) == r["played"]]
    if len(options) > 1:
        to = ord(options[0][2]) - 97 + 8 * (int(options[0][3]) - 1)
        nxt = next((x for x in later if x["white"][b] != r["white"][b]), None)
        if nxt is not None:
            options = [m for m in options if m[4].upper() == GLYPH[nxt["sq"][b][to]].upper()] or options
    return next((m for m in options if m.endswith("q")), options[0])


def replay(rows, rate=60.0):
    """Plays one game's records again by the rules of cpp/selfplay.cpp. Raises if a record does not fit."""
    fens = [fen(rows[0], 0), fen(rows[0], 1)]
    start = rows[0]["clock"].astype(float)
    clock, turn, now = start.copy(), [0.0, 0.0], 0.0
    first, moves, used, pend, todo = list(fens), [], 0, [None, None], [0, 1]
    side = lambda b: 0 if board.side_to_move(fens[b]) == "w" else 1
    while True:
        for b in todo:                                     # these players decide now
            legal = board.legal_moves(fens[b])
            if not legal:                                  # stuck: waits, without a record
                pend[b] = (now + 500, None, None)
                continue
            if used == len(rows):
                raise ValueError("records end too early")
            r = rows[used]
            used += 1
            if r["mover"] != b or not all(same(r, c, fens[c]) for c in (0, 1)):
                raise ValueError(f"record {used - 1} does not match the replay")
            pend[b] = (now + exact(float(r["spent"]), rate), pick(r, b, legal, rows[used:]) if r["played"] >= 0 else None, r)
        t, flag, b = min((min(pend[c][0], turn[c] + clock[c][side(c)]), turn[c] + clock[c][side(c)] >= pend[c][0], c) for c in (0, 1))
        flag, now, k = not flag, t, side(b)
        if flag:
            loser, how = b ^ k, "flag"
            break
        clock[b][k] -= now - turn[b]
        turn[b], todo = now, [b]
        _, mv, r = pend[b]
        if mv is None:
            continue
        cap, before = board.captured_piece(fens[b], mv), fens[b]
        fens[b] = board.play(before, mv)
        if cap:
            fens[1 - b] = board.add_to_hand(fens[1 - b], cap)
            if pend[1 - b][1] is None:                     # a sitting player looks again when a piece lands
                o = side(1 - b)
                clock[1 - b][o] -= now - turn[1 - b]
                turn[1 - b], todo = now, [1 - b, b]
        shown = clock.copy()
        for c in (0, 1):
            shown[c][side(c)] -= now - turn[c]
        moves.append({"n": len(moves) + 1, "t_ms": round(now), "board": b, "color": "wb"[k], "team": b ^ k, "move": mv,
                      "captured": cap, "spent_ms": round(float(r["spent"])), "pace": KIND[r["kind"]],
                      "clocks_ms": [[round(x) for x in c] for c in shown], "fens": list(fens),
                      "team0_win_chance": round(float(r["q"]), 3)})
        if board.is_mated(before, mv):
            loser, how = b ^ side(b), "mate"
            break
        if len(moves) > 600:
            loser, how = None, "ply cap"
            break
    if used != len(rows) or float(rows[0]["result"]) != (0.5 if loser is None else float(loser == 1)):
        raise ValueError("the replay ends differently")
    return {"game": int(rows[0]["game"]), "winner_team": None if loser is None else 1 - loser, "ended_by": how, "end_ms": round(now),
            "start_clocks_ms": [[round(x) for x in c] for c in start], "start_fens": first, "moves": moves}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=60, help="looks per second of clock the games were played with")
    a = ap.parse_args()
    data = np.load(gzip.open(a.records) if a.records.endswith(".gz") else a.records)
    os.makedirs(a.out, exist_ok=True)
    done = 0
    for g in np.unique(data["game"]):
        rows = data[data["game"] == g]
        game = replay(rows, a.rate)
        np.save(os.path.join(a.out, f"game_{g}.npy"), rows)
        with open(os.path.join(a.out, f"game_{g}.json"), "w") as f:
            json.dump(game, f, indent=1)
        done += 1
        if done == a.games:
            break


if __name__ == "__main__":
    main()
