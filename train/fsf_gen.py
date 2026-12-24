"""Generate two-board games for the one-mind net: plain Fairy-Stockfish on all four seats,
or, with --planner JSON (or @file), that bot setup playing itself.

  python3 train/fsf_gen.py --engine Fairy-Stockfish/src/stockfish --out /tmp/gen --seed 6000000 --games 5000

One log file per game (the BH_LOG_DIR layout). Restart-safe: finished games are skipped.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--games", type=int, default=5000)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--nodes", type=int, default=20000)
ap.add_argument("--random-plies", type=int, default=6)
ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
ap.add_argument("--planner", default=None, help="planner settings as JSON, or @file: both teams use this bot")
ap.add_argument("--real-clocks", action="store_true",
                help="players spend time as they like from uneven starting clocks (--nodes = nodes per second)")
ap.add_argument("--minutes", type=float, default=2.0, help="with --real-clocks: longest starting clock")
a = ap.parse_args()
flags = None
if a.planner:
    flags = json.loads(open(a.planner[1:]).read() if a.planner.startswith("@") else a.planner)
else:
    os.environ["BH_ALL_BASELINE"] = "1"
os.environ.update(BH_LOG_DIR=a.out, BH_UNIFORM_MS="1000",
                  BH_THINK_NODES=str(a.nodes), BH_RANDOM_PLIES=str(a.random_plies))
if a.real_clocks:
    for k in ("BH_UNIFORM_MS", "BH_ALL_BASELINE"):
        os.environ.pop(k, None)
    os.environ.update(BH_TIMED_GEN="1", BH_NPS=str(a.nodes), BH_CLOCK_SPREAD="0.95")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim.match import play_game  # noqa: E402  (reads the settings above)


def one(seed):
    if not os.path.exists(os.path.join(a.out, f"game_{seed}_1.jsonl")):
        try:
            play_game((a.engine, a.minutes if a.real_clocks else 1.0, True, seed, flags or {}, flags))
        except IndexError:                  # the random opening ran into a mate: skip this seed
            print("skipped seed", seed, flush=True)
    return seed


if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, range(a.seed, a.seed + a.games))):
            if i % 100 == 0:
                print(i, "games", flush=True)
