"""Positions the net plays badly, for self-play games to begin from (selfplay_loop.py --starts).

  python3 tools/weak_spots.py mates round_0031.npy --engine PATH --out mates.jsonl      # run on several cores: --part 0/4 ...
  python3 tools/weak_spots.py build round_0031.npy --mates mates.jsonl --fairy positions.jsonl.gz \
      --out training_data/weak_spots.jsonl.gz

Three kinds, in equal shares:
  mate   a move that walks into a forced mate from a playable position (found by `mates` in lost self-play games,
         and in the games against Fairy-Stockfish)
  drop   a missed drop away from the player's own king (from the games against Fairy-Stockfish)
  hand5  the enemy holds five pieces or more (any such position, at most two per game)
One game in five is held back, all its positions together, to test on.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from bughouse_bot import board  # noqa: E402
from bughouse_bot.onemind import move_index  # noqa: E402
from bughouse_bot.uci import Engine  # noqa: E402
from selfplay_games import fen  # noqa: E402

LOST = -800                       # centipawns: worse than this was lost already
KINDS = ("mate", "drop", "hand5")


def load(path):
    with (gzip.open(path) if path.endswith(".gz") else open(path, "rb")) as f:
        return np.load(f)


def mates(a):
    """Checks the last six moves of each losing player for ones that allow a forced mate."""
    rows, by = load(a.games), {}
    for i, r in enumerate(rows):
        b = int(r["mover"])
        team = b ^ (1 - int(r["white"][b]))
        if r["result"] == team and r["played"] >= 0:          # result: 1 if team 0 won
            by.setdefault((int(r["game"]), b), []).append(i)
    todo = [i for v in by.values() for i in v[-6:]]
    part, parts = map(int, a.part.split("/"))
    engine = Engine(a.engine)
    with open(a.out, "w") as out:
        for i in todo[part::parts]:
            r = rows[i]
            f = fen(r, int(r["mover"]))
            move = next((m for m in board.legal_moves(f) if move_index(m) == r["played"]), None)
            if not move:
                continue
            after = board.play(f, move)
            if board.legal_moves(after) and (engine.search(after, nodes=50_000).mate or 0) <= 0:
                continue
            before = engine.search(f, nodes=150_000)
            if (before.mate or 0) >= 0 and before.score() >= LOST:
                out.write(json.dumps({"row": i, "played": move, "best": before.bestmove}) + "\n")


def build(a):
    rng, rows, spots = np.random.default_rng(1), load(a.games), {k: [] for k in KINDS}

    def add(kind, game, fens, clock):
        spots[kind].append({"kind": kind, "game": game, "fens": fens, "clock": [[round(float(x), 2) for x in c] for c in clock]})

    def add_row(kind, i):
        add(kind, f"self {rows[i]['game']}", [fen(rows[i], 0), fen(rows[i], 1)], rows[i]["clock"] / 1000)

    for path in a.mates:
        for line in open(path):
            add_row("mate", json.loads(line)["row"])
    with gzip.open(a.fairy, "rt") as f:
        for r in map(json.loads, f):
            for name, kind in (("walks_into_mate", "mate"), ("misses_attacking_drop", "drop"), ("enemy_holds_5", "hand5")):
                if name in r["targets"]:
                    add(kind, f"fairy {r['game']}", [r["fen"], r["partner_fen"]][:: 1 if r["board"] == 0 else -1], r["clocks"])
    b, i = rows["mover"].astype(int), np.arange(len(rows))
    enemy_white = 1 - rows["white"][i, b]
    hand = rows["hand"][i, b].reshape(-1, 2, 5).sum(2)
    enemy = hand[i, 1 - enemy_white]                          # hands are White's first
    seen = {}
    for j in rng.permutation(np.flatnonzero(enemy >= 5)):
        g = int(rows["game"][j])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] <= 2 and len(spots["hand5"]) < a.per_kind:
            add_row("hand5", j)
    games = sorted({s["game"] for v in spots.values() for s in v})
    held = {g for g, x in zip(games, rng.random(len(games))) if x < 0.2}
    n = 0
    with gzip.open(a.out, "wt") as f:
        for kind, v in spots.items():
            train, test = ([s for s in v if (s["game"] in held) == h] for h in (False, True))
            again = max(1, round(a.per_kind / len(train)))    # repeated, so that every kind starts about as many games
            for s in [dict(x, held=False) for x in train for _ in range(again)] + [dict(x, held=True) for x in test]:
                f.write(json.dumps(s) + "\n")
                n += 1
            print(f"{kind}: {len(train)} to train from (each {again}x), {len(test)} held back")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("mates")
    m.add_argument("games")
    m.add_argument("--engine", required=True)
    m.add_argument("--part", default="0/1")
    m.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("games")
    b.add_argument("--mates", nargs="*", default=[])
    b.add_argument("--fairy", required=True)
    b.add_argument("--per-kind", type=int, default=1200)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    {"mates": mates, "build": build}[args.what](args)
