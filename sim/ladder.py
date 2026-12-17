"""Round-robin ladder: play registered bots against each other and log every game.

Each pair plays --games-per-pair games (even): every opening twice, once from
each side. Games are appended to ratings/games.jsonl as they finish, so an
interrupted run keeps what it played. Then run ratings/rate.py.

Usage:
  python3 -I sim/ladder.py --engine Fairy-Stockfish/src/stockfish \
      --bots fsf,piece-values,queen-sharp,x3 --games-per-pair 20 --seed 9000
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REG = json.load(open(os.path.join(ROOT, "ratings", "bots.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--bots", required=True, help="comma-separated names from ratings/bots.json")
    ap.add_argument("--pool", default="standard", choices=sorted(REG["pools"]))
    ap.add_argument("--games-per-pair", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default=os.path.join(ROOT, "ratings", "games.jsonl"))
    a = ap.parse_args()
    if a.games_per_pair % 2:
        ap.error("--games-per-pair must be even (each opening is played from both sides)")

    # match.py reads its settings from the environment at import time
    os.environ.update(REG["pools"][a.pool]["env"])
    sys.path.insert(0, ROOT)
    from multiprocessing import Pool
    from sim.match import play_game

    names = a.bots.split(",")
    for n in names:
        if n not in REG["bots"]:
            ap.error(f"unknown bot {n}")
        if n != REG["anchor"] and REG["bots"][n]["flags"] is None:
            ap.error(f"{n} has no flags in ratings/bots.json, so it cannot be played")

    jobs, meta = [], []
    for x, y in itertools.combinations(names, 2):
        # the "planner" side of play_game must be a planner bot; plain fsf is the baseline side
        if REG["bots"][x]["flags"] is None:
            x, y = y, x
        for g in range(a.games_per_pair):
            seed = a.seed + g // 2
            jobs.append((a.engine, a.minutes, g % 2 == 0, seed, REG["bots"][x]["flags"], REG["bots"][y]["flags"]))
            meta.append({"pool": a.pool, "a": x, "b": y, "seed": seed, "a_team0": g % 2 == 0})

    print(f"{len(jobs)} games, {len(names) * (len(names) - 1) // 2} pairs", file=sys.stderr)
    t0 = time.time()
    with Pool(a.procs) as pool, open(a.out, "a") as out:
        for i, (m, g) in enumerate(zip(meta, pool.imap(play_game, jobs)), 1):
            winner = {"planner": "a", "baseline": "b"}.get(g["winner"])
            rec = {**m, "winner": winner, "how": g["how"], "plies": g["plies"]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {m['a']} vs {m['b']} seed {m['seed']}: "
                  f"{rec['winner'] or 'draw'} by {g['how']}", file=sys.stderr)


if __name__ == "__main__":
    main()
