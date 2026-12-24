"""Train the one-mind net to copy recorded moves and predict who wins.

Needs only numpy and torch. Uses an Apple or NVIDIA GPU if there is one.
Saves a checkpoint every --save-min minutes and at every epoch; running the
same command again carries on from it.

  python3 train/train_onemind.py --data a.npz b.npz --out runs/pilot --ch 64 --blocks 6 --epochs 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from bughouse_bot.onemind import FLIP  # noqa: E402
from onemind_net import OneMind, load_weights  # noqa: E402

KEYS = ("sq", "hand", "castle", "clock", "white", "move", "evalp", "result", "mover", "game", "think")


def split(game):
    """A tenth of the openings are held out; a whole opening is in one side only."""
    return (game.astype(np.int64) * 2654435761 % 2 ** 32) % 10 == 0


class Batches:
    def __init__(self, d, dev):
        self.n = len(d["result"])
        self.t = {k: torch.from_numpy(d[k].astype(np.int64) if k == "move" else d[k]).to(dev) for k in KEYS if k != "game"}
        self.flip = torch.from_numpy(FLIP).to(dev)
        self.swap = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], device=dev)

    def get(self, ids, team1):
        """team1: bool per row, show the position from team 1's side instead of team 0's."""
        t = {k: v[ids] for k, v in self.t.items()}
        # Board order (A, B) = (0, 1) for team 0 and (1, 0) for team 1.
        def order(x):
            m = team1.view(-1, *[1] * (x.dim() - 1))
            return torch.where(m, x.flip(1), x)
        sq, hand, castle, clock, white, move, ev = (order(t[k]) for k in ("sq", "hand", "castle", "clock", "white", "move", "evalp"))
        think = order(t["think"]).long()
        # On board B the team is Black: turn it round.
        n = len(ids)
        sqb = self.swap[sq[:, 1].long()].view(n, 8, 8).flip(1).reshape(n, 64)
        sq = torch.stack([sq[:, 0].long(), sqb], 1)
        hand = torch.stack([hand[:, 0], hand[:, 1].roll(5, 1)], 1)
        castle = torch.stack([castle[:, 0], castle[:, 1].roll(2, 1)], 1)
        clock = torch.stack([clock[:, 0], clock[:, 1].flip(1)], 1)
        tm = torch.stack([white[:, 0], 1 - white[:, 1]], 1)
        mb = torch.where(move[:, 1] >= 0, self.flip[move[:, 1].clamp(min=0)], move[:, 1])
        move = torch.stack([move[:, 0], mb], 1)
        ev = torch.stack([ev[:, 0], torch.where(ev[:, 1] >= 0, 1 - ev[:, 1], ev[:, 1])], 1)
        res = torch.where(team1, 1 - t["result"], t["result"])
        return (sq, hand, castle, clock, tm), move, ev, res, think


class Pause:
    """While the pause file exists, save once and do nothing. Keeps count of the time spent paused."""

    def __init__(self, path, dev):
        self.path, self.dev, self.total, self.save = path, dev, 0.0, None

    def check(self):
        if not self.path or not os.path.exists(self.path):
            return
        t = time.time()
        if self.save:
            self.save()
        if self.dev == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        print("PAUSED", time.strftime("%H:%M:%S"), flush=True)
        while os.path.exists(self.path):
            time.sleep(2)
        self.total += time.time() - t
        print("RESUMED", time.strftime("%H:%M:%S"), flush=True)


def losses(out, move, ev, res, think):
    pol, v, e, th = out
    lp = F.cross_entropy(pol.reshape(-1, pol.shape[-1]), move.reshape(-1), ignore_index=-1)
    lv = F.binary_cross_entropy_with_logits(v, res)
    m = (ev >= 0).float()
    le = (F.binary_cross_entropy_with_logits(e, ev.clamp(min=0), reduction="none") * m).sum() / m.sum().clamp(min=1)
    # Copy the time choices of the side that went on to win more than those of the side that lost.
    tm = think >= 0
    won = torch.where(res > 0.5, 1.0, 0.25)[:, None].expand_as(think)
    ct = F.cross_entropy(th.reshape(-1, th.shape[-1]), think.reshape(-1).clamp(min=0), reduction="none").view_as(think)
    lt = (ct * won * tm).sum() / (won * tm).sum().clamp(min=1)
    return lp, lv, le, lt


@torch.no_grad()
def evaluate(net, val, dev, bs=1024, cap=60000, pause=None):
    net.eval()
    ids = torch.randperm(val.n, generator=torch.Generator().manual_seed(0))[:cap]
    s = {"n": 0, "own1": 0, "own5": 0, "own": 0, "opp1": 0, "opp": 0, "bce": 0.0, "acc": 0.0, "dec": 0, "th": 0, "th1": 0, "low": 0, "lowbce": 0.0}
    for i in range(0, len(ids), bs):
        if pause:
            pause.check()
        j = ids[i:i + bs].to(dev)
        mover = val.t["mover"][j].long()
        white = val.t["white"][j, mover]
        team1 = (white == 1) != (mover == 0)              # show the board from the mover's team
        inp, move, ev, res, think = val.get(j, team1)
        pol, v, _, th = net(*inp)
        tm = inp[4]
        top = pol.topk(5, -1).indices
        hit = top == move[..., None]
        own, opp = (move >= 0) & (tm == 1), (move >= 0) & (tm == 0)
        s["own"] += own.sum().item(); s["own1"] += hit[..., 0][own].sum().item(); s["own5"] += hit.any(-1)[own].sum().item()
        s["opp"] += opp.sum().item(); s["opp1"] += hit[..., 0][opp].sum().item()
        s["bce"] += F.binary_cross_entropy_with_logits(v, res, reduction="sum").item()
        ok = think >= 0
        s["th"] += ok.sum().item(); s["th1"] += (th.argmax(-1) == think)[ok].sum().item()
        low = (inp[3].amin((1, 2)) < 10000)                # someone is short of time
        s["low"] += low.sum().item()
        s["lowbce"] += F.binary_cross_entropy_with_logits(v[low], res[low], reduction="sum").item()
        d = res != 0.5
        s["dec"] += d.sum().item(); s["acc"] += ((v > 0) == (res > 0.5))[d].sum().item()
        s["n"] += len(j)
    net.train()
    return {"own_top1": s["own1"] / s["own"], "own_top5": s["own5"] / s["own"], "opp_top1": s["opp1"] / max(1, s["opp"]),
            "result_bce": s["bce"] / s["n"], "result_acc": s["acc"] / s["dec"], "positions": s["n"],
            "think_top1": s["th1"] / max(1, s["th"]), "low_time_bce": s["lowbce"] / max(1, s["low"]), "low_time": s["low"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--one-board", action="store_true", help="same net without the link between the boards")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None, help="start from this net's weights (same size)")
    ap.add_argument("--value-weight", type=float, default=0.5, help="weight of the match result; high values memorize games")
    ap.add_argument("--save-min", type=float, default=5)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (speed test)")
    ap.add_argument("--max-min", type=float, default=None, help="save and stop after this many minutes")
    ap.add_argument("--pause-file", default=None, help="training waits, using no GPU or CPU, while this file exists")
    ap.add_argument("--rest", type=float, default=0.0, help="idle this fraction of the time, to run cooler")
    ap.add_argument("--gpu-only", action="store_true", help="refuse to train on the CPU, and use one CPU thread")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if a.gpu_only:
        torch.set_num_threads(1)
        if dev == "cpu":
            sys.exit("no GPU available, and --gpu-only is set")
    parts = []
    for k, p in enumerate(a.data):
        with np.load(p) as z:
            part = {key: z[key] for key in KEYS if key in z.files}
        # Games without real clocks say nothing about how long to think.
        part.setdefault("think", np.full((len(part["result"]), 2), -1, np.int8))
        parts.append(part)
    d = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    va = split(d["game"])
    train, val = Batches({k: v[~va] for k, v in d.items()}, dev), Batches({k: v[va] for k, v in d.items()}, dev)
    torch.manual_seed(0)
    net = OneMind(a.ch, a.blocks, not a.one_board).to(dev, memory_format=torch.channels_last)
    if a.init:
        load_weights(net, torch.load(a.init, map_location=dev, weights_only=True)["model"])
    decay = [p for p in net.parameters() if p.dim() > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-2},
                             {"params": [p for p in net.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=a.lr)
    per_epoch = train.n // a.bs
    total = int(per_epoch * a.epochs)
    os.makedirs(a.out, exist_ok=True)
    ck_path, log_path = os.path.join(a.out, "ckpt.pt"), os.path.join(a.out, "log.jsonl")
    step = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=True)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print("carrying on from step", step, flush=True)

    def save():
        torch.save({"cfg": net.cfg, "model": net.state_dict(), "opt": opt.state_dict(), "step": step}, ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)

    def export(name):
        torch.save({"cfg": net.cfg, "model": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}},
                   os.path.join(a.out, name))

    print(f"{dev}: {sum(p.numel() for p in net.parameters())} weights, {train.n} training and {val.n} held-out positions, "
          f"{total} steps", flush=True)
    pause = Pause(a.pause_file, dev)
    pause.save = save
    clock = lambda: time.time() - pause.total             # time spent training, pauses left out
    t0 = last = clock()
    s0, run = step, []
    order, epoch = None, -1
    while step < total:
        if step // per_epoch != epoch:
            epoch = step // per_epoch
            order = torch.randperm(train.n, generator=torch.Generator().manual_seed(epoch))
        pause.check()
        ts = time.time()
        i = step % per_epoch
        ids = order[i * a.bs:(i + 1) * a.bs].to(dev)
        frac = step / total
        lr = a.lr * min(1, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = float(lr)      # a plain number, so the checkpoint loads again
        inp, move, ev, res, think = train.get(ids, torch.rand(len(ids), device=dev) < 0.5)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dev == "cpu"):
            out = net(*inp)
        lp, lv, le, lt = losses([o.float() for o in out], move, ev, res, think)
        opt.zero_grad(set_to_none=True)
        (lp + a.value_weight * lv + 0.5 * le + 0.2 * lt).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        step += 1
        if step % 20 == 0:
            run.append((lp.item(), lv.item(), le.item()))
        if a.rest:
            time.sleep((time.time() - ts) * a.rest / (1 - a.rest))
        if step % 200 == 0:
            el = clock() - t0
            print(f"step {step}/{total} policy {np.mean([r[0] for r in run]):.3f} result {np.mean([r[1] for r in run]):.3f} "
                  f"eval {np.mean([r[2] for r in run]):.3f} {(step - s0) * a.bs / el:.0f} pos/s, "
                  f"{(total - step) * el / (step - s0) / 60:.0f} min left", flush=True)
            run = []
        stop = (a.max_steps and step - s0 >= a.max_steps) or (a.max_min and clock() - t0 > a.max_min * 60)
        if step % per_epoch == 0 or step == total or stop:
            m = evaluate(net, val, dev, pause=pause)
            print(f"== step {step}", json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "epoch": step / per_epoch, **m}) + "\n")
            save()
            if step % per_epoch == 0:         # keep one net per pass: the last is not always the best
                export(f"net_ep{step // per_epoch}.pt")
        elif clock() - last > a.save_min * 60:
            save(); last = clock()
        if stop:
            return
    export("net.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
