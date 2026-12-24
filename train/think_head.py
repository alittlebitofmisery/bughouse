"""Relearns only the net's sense of time (instant, normal, long, sit) from self-play records; all else stays.

  python3 train/think_head.py --net models/onemind_selfplay.pt --out new.pt records1.npy records2.npy
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfplay_loop as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(1)
    ck = torch.load(a.net, map_location="cpu", weights_only=True)
    net = L.OneMind(**ck["cfg"])
    L.load_weights(net, {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    net.eval()
    parts = []
    for i, f in enumerate(a.records):
        r = np.load(f)
        r["game"] += 10_000_000 * i
        parts.append(r)
    rows = np.concatenate(parts)
    held_out = torch.from_numpy(np.tile(rows["game"] % 8 == 0, 2))
    data, seen = L.SelfRows(rows, "cpu"), []
    net.think.register_forward_pre_hook(lambda _, x: seen.append(x[0].detach()))
    X, T = [], []
    with torch.no_grad():                       # what the head is shown, for every position from both teams' sides
        for team in (False, True):
            for ids in torch.arange(data.n).split(512):
                inp, slot, _, _, think, *_ = data.get(ids, torch.full((len(ids),), team))
                seen.clear()
                net(*inp)
                X.append(seen[0].view(len(ids), 2, -1)[torch.arange(len(ids)), slot])
                T.append(think)
    X, T = torch.cat(X), torch.cat(T)
    known = T.sum(1) > 0
    test, train = held_out & known, torch.nonzero(known & ~held_out)[:, 0]

    def report(tag):
        with torch.no_grad():
            p = net.think(X[test]).softmax(1)
        print(tag, f"loss {-(p.log() * T[test]).sum(1).mean():.4f}, guesses {p.mean(0).numpy().round(3)}, wanted {T[test].mean(0).numpy().round(3)}", flush=True)

    report("before:")
    opt = torch.optim.AdamW(net.think.parameters(), lr=1e-3, weight_decay=1e-2)
    for k in range(a.passes):
        for b in train[torch.randperm(len(train))].split(512):
            loss = -(F.log_softmax(net.think(X[b]), 1) * T[b]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        report(f"pass {k + 1}:")
    new = net.state_dict()
    for k in ck["model"]:
        if k.startswith("think."):
            ck["model"][k] = new[k].half()
    L.save(a.out, ck)


if __name__ == "__main__":
    main()
