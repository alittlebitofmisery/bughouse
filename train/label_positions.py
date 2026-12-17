"""Score positions from game files with an engine search, for value-net training.

Reads per-game jsonl files (chesscom_import.py or BH_LOG_DIR layout), keeps
every --every-th position, searches each with --nodes, and writes the same
rows with cp/mate filled in plus a weight: --strong-weight for games where
both players are rated --strong-rating or more (ratings come from the
chess.com archive files given with --archives).

Restart-safe: a game whose output file exists is skipped.

  python3 train/label_positions.py --data data_cc --out data_cc_labeled \
      --engine Fairy-Stockfish/src/stockfish --archives 'cc/months/*.json'
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot.uci import Engine  # noqa: E402

A = None
ENG = None
RATING: dict = {}


def init(args, rating):
    global A, ENG, RATING
    A, RATING = args, rating
    ENG = Engine(args.engine)
    ENG.new_game()


def work(path):
    name = os.path.basename(path)
    out = os.path.join(A.out, name)
    if os.path.exists(out):
        return 0
    uuid = name[3:-6] if name.startswith("cc_") else name
    r = RATING.get(uuid)
    w = A.strong_weight if (r is not None and r >= A.strong_rating) else 1.0
    rows = [json.loads(l) for l in open(path)]
    keep = []
    for i, row in enumerate(rows):
        if i % A.every != A.every - 1 and row.get("plies_left", 99) > 2:
            continue
        res = ENG.search(row["fen"], nodes=A.nodes)
        row["cp"], row["mate"], row["w"], row["rating"] = res.cp, res.mate, w, r
        keep.append(row)
    with open(out + ".tmp", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in keep)
    os.replace(out + ".tmp", out)
    return len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--archives", default=None, help="glob of chess.com archive json files (for ratings)")
    ap.add_argument("--nodes", type=int, default=40_000)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--strong-rating", type=int, default=2000)
    ap.add_argument("--strong-weight", type=float, default=2.0)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    rating = {}
    if a.archives:
        for f in glob.glob(a.archives):
            for g in json.load(open(f)).get("games", []):
                if g.get("rules") == "bughouse":
                    rating[g["uuid"]] = min(g["white"].get("rating", 0), g["black"].get("rating", 0))
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, "*.jsonl")))
    done = 0
    with mp.Pool(a.procs, initializer=init, initargs=(a, rating)) as pool:
        for i, n in enumerate(pool.imap_unordered(work, files, chunksize=20)):
            done += n
            if i % 2000 == 0:
                print(f"{i}/{len(files)} games, {done} positions", flush=True)
    print("LABEL DONE", done, flush=True)


if __name__ == "__main__":
    main()
