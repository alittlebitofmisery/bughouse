"""Train the bughouse value net on self-play positions.

Each training row is one position from a logged game (see BH_LOG_DIR in
sim/match.py): the fen, the engine's score for the side to move, and whether
that side's team went on to win the match. The target mixes the two:

    target = lam * match_result + (1 - lam) * engine_win_chance

Usage:
  python3 train/train_value.py --data /tmp/nndata --out models/value.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board                            # noqa: E402
from bughouse_bot.valuenet import N_BOARD, N_IN, N_IN2, Adam, ValueNet, dense, featurize, featurize2  # noqa: E402


def engine_wp(row):
    if row.get("mate") is not None:
        return 1.0 if row["mate"] > 0 else 0.0
    if row.get("cp") is not None:
        return 1 / (1 + 10 ** (-row["cp"] / 400))
    return None


def load(paths, lam, max_plies_left=None):
    two = getattr(load, "two_board", False)
    feats, targets, results, ewps, weights = [], [], [], [], []
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if max_plies_left is not None and r.get("plies_left", 0) > max_plies_left:
                    continue
                e = engine_wp(r)
                if r["result"] is None:          # perturb_hands.py rows: engine score only
                    if e is None:
                        continue
                    r["result"] = e
                    t = e
                else:
                    t = r["result"] if e is None else lam * r["result"] + (1 - lam) * e
                if two:
                    if "pfen" not in r:
                        continue
                    feats.append(featurize2(r["fen"], r["pfen"]))
                else:
                    feats.append(featurize(r["fen"]))
                targets.append(t)
                results.append(r["result"])
                ewps.append(0.5 if e is None else e)
                weights.append(r.get("w", 1.0))
    load.weights = np.array(weights, np.float32)
    return feats, np.array(targets, np.float32), np.array(results, np.float32), np.array(ewps, np.float32)


def bce(y, t):
    y = np.clip(y, 1e-6, 1 - 1e-6)
    return float(-np.mean(t * np.log(y) + (1 - t) * np.log(1 - y)))


def predict_all(net, feats, bs=4096):
    return np.concatenate([net.forward(dense(feats[i:i + bs]))[0] for i in range(0, len(feats), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/value.npz")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", default=None, help="start from this net (fine-tuning)")
    ap.add_argument("--max-plies-left", type=int, default=None,
                    help="only positions this close to the end of the game (rows with plies_left)")
    ap.add_argument("--two-board", action="store_true",
                    help="two-board net: rows need pfen (the other board), see valuenet.featurize2")
    a = ap.parse_args()
    load.two_board = a.two_board

    files = sorted(glob.glob(os.path.join(a.data, "*.jsonl")))
    random.Random(0).shuffle(files)
    n_val = max(1, len(files) // 10)
    val_f, tr_f = files[:n_val], files[n_val:]
    Xtr, Ttr, _, _ = load(tr_f, a.lam, a.max_plies_left)
    Wtr = load.weights
    Xva, Tva, Rva, Eva = load(val_f, a.lam, a.max_plies_left)
    print(f"train {len(Xtr)} positions from {len(tr_f)} games, val {len(Xva)} from {len(val_f)} games", flush=True)

    net = ValueNet.load(a.init) if a.init else ValueNet(n_in=N_IN2 if a.two_board else N_IN)
    if a.two_board and net.p["W1"].shape[0] == N_IN:
        # Start a two-board net from a single-board one: copy its weights for this
        # board and its hands; the other board's weights start at zero.
        old_p, net = net.p, ValueNet(n_in=N_IN2)
        W1 = np.zeros_like(net.p["W1"])
        W1[:N_BOARD] = old_p["W1"][:N_BOARD]
        W1[2 * N_BOARD:2 * N_BOARD + 10] = old_p["W1"][N_BOARD:]
        net.p.update({k: v.copy() for k, v in old_p.items() if k != "W1"})
        net.p["W1"] = W1
    opt = Adam(net.p, lr=a.lr)
    order = np.arange(len(Xtr))
    rng = np.random.default_rng(0)
    best = None
    for ep in range(a.epochs):
        t0 = time.time()
        rng.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), a.bs):
            ids = order[i:i + a.bs]
            loss, g = net.grads(dense([Xtr[j] for j in ids]), Ttr[ids], Wtr[ids])
            opt.step(g)
            tot += loss * len(ids)
        if ep == int(a.epochs * 0.7):
            opt.lr *= 0.3
        y = predict_all(net, Xva)
        vl, vr = bce(y, Tva), bce(y, Rva)
        print(f"epoch {ep + 1}: train {tot / len(order):.4f}  val(target) {vl:.4f}  val(result) {vr:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if best is None or vr < best:
            best = vr
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            net.save(a.out)

    net = ValueNet.load(a.out)
    y = predict_all(net, Xva)
    report = {
        "val_positions": len(Xva),
        "bce_vs_result": {"net": bce(y, Rva), "engine_score_only": bce(Eva, Rva),
                          "coin_flip": bce(np.full_like(Rva, 0.5), Rva)},
    }
    if a.two_board:
        print(json.dumps(report, indent=1))
        with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
            json.dump(report, f, indent=1)
        return
    # What the net learned about pieces in hand: average change in the side to
    # move's win chance when one more piece of each kind lands in their hand.
    sample_fens = []
    for p in val_f:
        with open(p) as f:
            sample_fens += [json.loads(x)["fen"] for x in f]
    sample_fens = random.Random(1).sample(sample_fens, min(3000, len(sample_fens)))
    base = net.predict_fens(sample_fens)
    values = {}
    for pc in "PNBRQ":
        plus = net.predict_fens([board.add_to_hand(f, pc if board.side_to_move(f) == "w" else pc.lower())
                                 for f in sample_fens])
        values[pc] = float(np.mean(plus - base))
    report["hand_value_win_chance"] = values
    report["hand_value_pawn_units"] = {k: round(v / values["P"], 2) for k, v in values.items()} if values["P"] > 0 else None
    print(json.dumps(report, indent=1))
    with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
