"""Tune the planner / team-brain settings by self-play (SPSA).

Each iteration nudges every setting up or down at random, plays the "+" team
against the "-" team (2 openings, each from both sides, uniform 1 s clocks),
and moves the settings towards whichever side scored better.

Usage:
  python3 train/spsa.py --engine /path/to/stockfish --hours 8 --out results/spsa
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("BH_UNIFORM_MS", "1000")
os.environ.setdefault("BH_THINK_NODES", "100000")

from sim.match import play_game  # noqa: E402

# name: (min, max, start, perturbation size, integer?)
PARAMS = {
    "brain.margin":           (0.0, 0.25, 0.05, 0.03, False),
    "brain.partner_weight":   (0.2, 3.0, 1.0, 0.3, False),
    "brain.my_candidates":    (2, 8, 5, 1.0, True),
    "mated_sit_floor_ms":     (500, 20000, 2000, 1500, False),
    "stall_needs_hope":       (0.0, 0.6, 0.0, 0.08, False),
}


def to_flags(theta: dict) -> dict:
    flags = {"brain": True, "brain_cfg": {}}
    for k, v in theta.items():
        lo, hi, _, _, is_int = PARAMS[k]
        v = min(hi, max(lo, v))
        v = int(round(v)) if is_int else v
        if k.startswith("brain."):
            flags["brain_cfg"][k[6:]] = v
        else:
            flags[k] = v
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/spsa")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.jsonl")
    theta = {k: p[2] for k, p in PARAMS.items()}
    it = 0
    if a.resume and os.path.exists(log_path):
        with open(log_path) as f:
            lines = [json.loads(x) for x in f if x.strip()]
        if lines:
            theta, it = lines[-1]["theta"], lines[-1]["iter"]
    deadline = time.time() + a.hours * 3600
    rng = random.Random(12345 + it)
    with Pool(a.procs) as pool:
        while time.time() < deadline:
            it += 1
            # Small steps: a 4-game round is mostly noise, so the signal only
            # shows up over many rounds.
            lr = max(0.05, 0.2 / (1 + it / 150))
            delta = {k: rng.choice((-1, 1)) for k in PARAMS}
            plus = {k: theta[k] + PARAMS[k][3] * delta[k] for k in PARAMS}
            minus = {k: theta[k] - PARAMS[k][3] * delta[k] for k in PARAMS}
            fp, fm = to_flags(plus), to_flags(minus)
            seed = 50_000 + 2 * it
            jobs = [(a.engine, a.minutes, side == 0, seed + o, fp, fm) for o in range(2) for side in range(2)]
            games = pool.map(play_game, jobs)
            # "planner" = the + team in these games
            score = sum(1 if g["winner"] == "planner" else -1 if g["winner"] == "baseline" else 0 for g in games)
            score /= len(games)
            for k in PARAMS:
                lo, hi = PARAMS[k][0], PARAMS[k][1]
                theta[k] = min(hi, max(lo, theta[k] + lr * PARAMS[k][3] * score * delta[k]))
            rec = {"iter": it, "time": time.strftime("%H:%M:%S"), "score": score, "lr": round(lr, 3),
                   "theta": theta, "flags": to_flags(theta)}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    # Final answer: the average over the second half of the run (Polyak
    # averaging), which smooths out the random walk of single rounds.
    with open(log_path) as f:
        lines = [json.loads(x) for x in f if x.strip()]
    tail = lines[len(lines) // 2:]
    avg = {k: sum(r["theta"][k] for r in tail) / len(tail) for k in PARAMS}
    with open(os.path.join(a.out, "best.json"), "w") as f:
        json.dump({"theta": avg, "flags": to_flags(avg), "rounds": len(lines)}, f, indent=1)


if __name__ == "__main__":
    main()
