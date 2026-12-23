"""Hand-value training rows: copy positions and drop one extra piece into a hand.

For a value net to judge what a piece in hand is worth, it needs positions that
differ only by that piece. This samples rows from labelled game files, adds a
random piece (P N B R Q) to the side to move's hand or the opponent's, and
writes them as game files with no result. Score them with label_positions.py
(--every 1); train_value.py then uses the engine score as the target for rows
whose result is null.

  python3 train/perturb_hands.py --data /tmp/sp2/lab --out /tmp/sp3/raw --n 60000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--per-file", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.data, "*.jsonl"))):
        with open(p) as f:
            rows += [json.loads(x) for x in f]
    rng.shuffle(rows)
    out, k = [], 0
    for r in rows:
        if len(out) >= a.n:
            break
        if not board.legal_moves(r["fen"]):
            continue
        pc = rng.choice("PNBRQ")
        own = rng.random() < 0.5
        white = board.side_to_move(r["fen"]) == "w"
        c = pc if own == white else pc.lower()
        row = {k2: r[k2] for k2 in ("fen", "pfen", "team") if k2 in r}
        row.update(fen=board.add_to_hand(r["fen"], c), result=None, perturbed=c)
        out.append(row)
    os.makedirs(a.out, exist_ok=True)
    for i in range(0, len(out), a.per_file):
        with open(os.path.join(a.out, f"pert_{i // a.per_file:05d}.jsonl"), "w") as f:
            for row in out[i:i + a.per_file]:
                f.write(json.dumps(row) + "\n")
    print(len(out), "rows")


if __name__ == "__main__":
    main()
