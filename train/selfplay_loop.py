"""Self-play for the one-mind net: play, train, test, save, repeat.

Each round the current net plays itself on real, uneven clocks with a little
randomness, learns from the search's choices and the results, and then has to
beat the net it came from. Saves after every round. Run the same command again
to carry on; create the file OUT/stop to finish the current step, save and stop.

  python3 train/selfplay_loop.py --out runs/sp --init models/onemind_clock.pt \
      --engine engine/src/stockfish --hours 3
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "cpp")]
import engine as E  # noqa: E402
from bughouse_bot.onemind import FLIP  # noqa: E402
from bughouse_bot.uci import Engine as Fairy  # noqa: E402
from onemind_net import OneMind, load_weights  # noqa: E402
from train_onemind import KEYS, Batches, losses, split  # noqa: E402


class Stop(Exception):
    pass


# ---------------------------------------------------------------- playing

class Player:
    """Self-play on several sets of games that take turns, so the CPU prepares one batch while the GPU
    answers the other. Games still under way when a round ends carry on in the next one: cutting them
    off would leave only the short games to learn from. The net is updated in place between rounds."""

    def __init__(self, net, games, team, engines, starts=None):
        threads = max(1, E.cores() // engines)
        self.eng = [E.Engine([net], dict(games, games=games["games"] // engines, seed=games["seed"] + k, record=1), [team, team], threads, starts)
                    for k in range(engines)]

    def play(self, positions, check):
        """Plays until about `positions` positions from finished games are in."""
        rows, done, lock, errors, stop = [], [], threading.Lock(), [], threading.Event()
        asked0, t0 = sum(e.asked for e in self.eng), time.time()

        def work(k, eng):
            try:
                while not stop.is_set():
                    eng.step()
                    if eng.rows_ready() > 2000:
                        r, d = eng.take()
                        r["game"] = r["game"] * len(self.eng) + k
                        with lock:
                            rows.append(r); done.append(d)
                            if sum(map(len, rows)) >= positions:
                                stop.set()
            except Exception as e:                        # noqa: BLE001 - passed on below
                errors.append(e)
                stop.set()

        th = [threading.Thread(target=work, args=x) for x in enumerate(self.eng)]
        for t in th:
            t.start()
        try:
            while not stop.wait(1):
                check()
        finally:
            stop.set()
            for t in th:
                t.join()
        if errors:
            raise errors[0]
        rows, done, sec = np.concatenate(rows), np.concatenate(done), time.time() - t0
        return rows, done, {"positions": len(rows), "games": len(done), "sec": round(sec),
                            "net_answers_per_s": round((sum(e.asked for e in self.eng) - asked0) / sec)}


def score(done, side=0):
    w, l = int((done["winner"] == side).sum()), int((done["winner"] == 1 - side).sum())
    return w, l, len(done) - w - l


def duel(a, b, n, seed, team, check, starts=None):
    """n games, every opening once from each side. (won, lost, drawn) for net a.
    starts: begin every game from one of these positions instead."""
    eng = E.Engine([a, b], dict(games=n, max_games=n, seed=seed, spread=0.6, random_plies=4, paired=1, start_share=1 if starts else 0),
                   [team, dict(team, net=1)], starts=starts)
    while eng.step():
        check()
    return score(eng.take()[1])


def against_fairy(net, path, n, seed, team, check, nps=150_000, uniform_nodes=0, procs=None, minutes=1.0, spread=0.6):
    """The net against plain Fairy-Stockfish on all cores, by the rules of sim/match.py."""
    procs = procs or max(1, E.cores() - 1)
    free: Queue = Queue()
    fairies = [Fairy(path) for _ in range(procs)]
    for f in fairies:
        f.new_game()
        free.put(f)
    if uniform_nodes:
        team, spread = dict(team, timed=0), 0
    eng = E.Engine([net], dict(games=n, max_games=n, seed=seed, spread=spread, random_plies=2, paired=1, minutes=minutes),
                   [team, dict(external=1, timed=0 if uniform_nodes else 1)])

    def think(fen, me):
        f = free.get()
        try:
            r = f.search(fen, nodes=uniform_nodes or int(max(50.0, me / 35) * nps / 1000))
        finally:
            free.put(f)
        return r.bestmove, 1000.0 if uniform_nodes else r.nodes / nps * 1000

    busy = {}
    try:
        with ThreadPoolExecutor(procs) as pool:
            while eng.live():
                check()
                asked = eng.step()
                for g, _, fen, _, clk in eng.outside():
                    if g not in busy:
                        busy[g] = pool.submit(think, fen, clk[0])
                ready = [g for g, x in busy.items() if x.done()]
                if not ready and not asked and busy:
                    next(iter(busy.values())).exception()          # nothing else to do: wait for one
                    ready = [g for g, x in busy.items() if x.done()]
                for g in ready:
                    eng.answer(g, *busy.pop(g).result())
    finally:
        for f in fairies:
            f.close()
    d = eng.take()[1]
    return score(d), d


# ---------------------------------------------------------------- learning

class SelfRows:
    """Self-play positions on the training device, shown from either team's side."""

    def __init__(self, rows, dev):
        keys = ("sq", "hand", "castle", "clock", "white", "mover", "idx", "prob", "think", "q", "result", "sims")
        self.t = {k: torch.from_numpy(np.ascontiguousarray(rows[k])).to(dev) for k in keys}
        self.n = len(rows)
        self.flip = torch.from_numpy(FLIP).to(dev)
        self.swap = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], device=dev)

    def get(self, ids, team1):
        t = {k: v[ids] for k, v in self.t.items()}
        n = len(ids)
        def order(x):
            return torch.where(team1.view(-1, *[1] * (x.dim() - 1)), x.flip(1), x)
        sq, hand, castle, clock, white = (order(t[k]) for k in ("sq", "hand", "castle", "clock", "white"))
        sq = torch.stack([sq[:, 0].long(), self.swap[sq[:, 1].long()].view(n, 8, 8).flip(1).reshape(n, 64)], 1)
        hand = torch.stack([hand[:, 0], hand[:, 1].roll(5, 1)], 1)
        castle = torch.stack([castle[:, 0], castle[:, 1].roll(2, 1)], 1)
        clock = torch.stack([clock[:, 0], clock[:, 1].flip(1)], 1)
        tm = torch.stack([white[:, 0], 1 - white[:, 1]], 1)
        slot = t["mover"].long() ^ team1.long()                  # 0: the board where the shown team is White
        idx = t["idx"].long().clamp(min=0)
        idx = torch.where(slot[:, None] == 1, self.flip[idx], idx)
        res, q = (torch.where(team1, 1 - t[k], t[k]) for k in ("result", "q"))
        return (sq, hand, castle, clock, tm), slot, idx, t["prob"], t["think"], res, q, t["sims"]


def self_losses(out, slot, idx, prob, think, res, q, sims, q_share, min_looks=16):
    pol, v, _, th = out
    r = torch.arange(len(slot), device=slot.device)
    lp = -(F.log_softmax(pol[r, slot], -1).gather(1, idx) * prob).sum(1)
    w = (sims >= min_looks).float()                              # a glance teaches little about the best move
    lp = (lp * w).sum() / w.sum().clamp(min=1)
    lv = F.binary_cross_entropy_with_logits(v, (1 - q_share) * res + q_share * q)
    known = think.sum(1)
    lt = -(F.log_softmax(th[r, slot], -1) * think).sum() / known.sum().clamp(min=1)
    return lp, lv, lt


def tune(on):
    """Lets the GPU library time its options for every new batch size. Pays off only where the size stays the
    same: in the test matches it changes all the time, and the timing would take longer than the games."""
    torch.backends.cudnn.benchmark = on


def learn(net, opt, avg, new, old, steps, a, dev, check):
    """`new`: self-play positions; `old`: recorded games mixed in, so the net keeps what it copied."""
    net.train()
    tune(True)
    n_old = int(a.bs * a.old_share) if old else 0
    pairs = list(zip(avg.state_dict().values(), net.state_dict().values()))
    smooth = [list(x) for x in zip(*[p for p in pairs if p[0].is_floating_point()])]
    counts = [p for p in pairs if not p[0].is_floating_point()]
    tot, t0 = np.zeros(3), time.time()
    for s in range(steps):
        if s % 20 == 0:
            check()
        ids = torch.randint(new.n, (a.bs - n_old,), device=dev)
        inp, *tgt = new.get(ids, torch.rand(len(ids), device=dev) < 0.5)
        if n_old:
            j = torch.randint(old.n, (n_old,), device=dev)
            inp2, move, ev, res, think = old.get(j, torch.rand(n_old, device=dev) < 0.5)
            inp = tuple(torch.cat([x, y.to(x.dtype)]) for x, y in zip(inp, inp2))
        with torch.autocast(dev, dtype=torch.bfloat16):
            out = net(*inp)
        out = [o.float() for o in out]
        k = len(ids)
        lp, lv, lt = self_losses([o[:k] for o in out], *tgt, a.q_share, a.min_looks)
        loss = lp + a.value_weight * lv + 0.2 * lt
        if n_old:
            p2, v2, e2, t2 = losses([o[k:] for o in out], move, ev, res, think)
            loss = loss + n_old / k * (p2 + 0.1 * v2 + 0.5 * e2 + 0.2 * t2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        with torch.no_grad():                                    # the net that plays is a running average
            torch._foreach_lerp_(smooth[0], smooth[1], 1 - a.average)
            for x, y in counts:
                x.copy_(y)
        if s % 10 == 0:
            tot += [lp.item(), lv.item(), lt.item()]
    tune(False)
    k = max(1, math.ceil(steps / 10))
    return {"steps": steps, "policy_loss": round(tot[0] / k, 4), "result_loss": round(tot[1] / k, 4), "think_loss": round(tot[2] / k, 4),
            "positions_per_s": round(steps * a.bs / (time.time() - t0))}


@torch.no_grad()
def judge(net, new, q_share, min_looks, dev, cap=20000):
    """How well the net foresees games it has not trained on: this round's, before learning from them."""
    net.eval()
    tot = np.zeros(4)
    for i in range(0, min(cap, new.n), 1000):
        ids = torch.randint(new.n, (1000,), device=dev)
        inp, slot, idx, prob, think, res, q, sims = new.get(ids, torch.rand(1000, device=dev) < 0.5)
        pol, v, _, th = (o.float() for o in net(*inp))
        lp, _, _ = self_losses((pol, v, None, th), slot, idx, prob, think, res, q, sims, q_share, min_looks)
        d = res != 0.5
        tot += [lp.item(), F.binary_cross_entropy_with_logits(v, res).item(), ((v > 0) == (res > 0.5))[d].float().mean().item(), 1]
    return {"policy_loss": round(tot[0] / tot[3], 4), "result_bce": round(tot[1] / tot[3], 4), "result_acc": round(tot[2] / tot[3], 4)}


# ---------------------------------------------------------------- the loop

def save(path, obj):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def export(net, path):
    save(path, {"cfg": net.cfg, "model": {k: v.detach().half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}})


def old_games(paths, dev):
    parts = []
    for p in paths:
        with np.load(p) as z:
            d = {k: z[k] for k in KEYS if k in z.files}
        d.setdefault("think", np.full((len(d["result"]), 2), -1, np.int8))
        keep = ~split(d["game"])
        parts.append({k: v[keep] for k, v in d.items()})
    return Batches({k: np.concatenate([p[k] for p in parts]) for k in KEYS}, dev) if parts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True, help="net to start from")
    ap.add_argument("--engine", default=None, help="Fairy-Stockfish, for the tests against it")
    ap.add_argument("--old", nargs="*", default=[], help="recorded games (.npz) to keep mixing in")
    ap.add_argument("--old-share", type=float, default=0.2)
    ap.add_argument("--hours", type=float, default=1.0, help="no new round starts after this long; the round under way is finished")
    ap.add_argument("--rounds", type=int, default=10 ** 6)
    ap.add_argument("--positions", type=int, default=400_000, help="new positions per round")
    ap.add_argument("--window", type=int, default=5, help="learn from the last this many rounds")
    ap.add_argument("--reuse", type=float, default=4.0, help="how often a position is learned from, on average")
    ap.add_argument("--games", type=int, default=2048, help="games in play at once")
    ap.add_argument("--engines", type=int, default=2)
    ap.add_argument("--rate", type=float, default=60, help="looks per second of clock in self-play")
    ap.add_argument("--no-sit", action="store_true", help="never sit by choice, in play and in the tests")
    ap.add_argument("--sit-gain", type=float, default=0.02, help="sit only if the search expects this much more from it than from the best move")
    ap.add_argument("--study", type=float, default=0.25, help="share of positions searched deeper, after the move is chosen, to learn from")
    ap.add_argument("--study-sims", type=int, default=128)
    ap.add_argument("--min-looks", type=int, default=16, help="learn moves only from searches at least this deep; results are learned from every position")
    ap.add_argument("--starts", default=None, help="positions for some games to begin from (train/weak_spots.py)")
    ap.add_argument("--start-share", type=float, default=0.25, help="share of games that begin from one of them")
    ap.add_argument("--start-test-games", type=int, default=0, help="games a round against the previous net from the positions kept out of training")
    ap.add_argument("--test-games", type=int, default=600, help="new net against the net it came from")
    ap.add_argument("--fairy-games", type=int, default=100)
    ap.add_argument("--fairy-every", type=int, default=4, help="0: never during the run")
    ap.add_argument("--duel-rate", type=float, default=60, help="looks per second of clock when the new net plays the last one")
    ap.add_argument("--test-rate", type=float, default=200, help="looks per second of clock against Fairy-Stockfish")
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=3, help="after this many nets in a row lose their match, learn on from the best one, half as fast")
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--q-share", type=float, default=0.3, help="part of the result target taken from the search's own verdict")
    ap.add_argument("--average", type=float, default=0.995)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.join(a.out, "games"), exist_ok=True)
    stop_file, t_start = os.path.join(a.out, "stop"), time.time()
    if os.path.exists(stop_file):
        os.remove(stop_file)

    def check():
        if os.path.exists(stop_file):
            raise Stop

    ck = torch.load(a.init, map_location="cpu", weights_only=True)
    def fresh():
        n = OneMind(**ck["cfg"])
        load_weights(n, {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        return n.to(dev, memory_format=torch.channels_last)
    net, avg, best = fresh(), fresh(), fresh()
    avg.load_state_dict(net.state_dict()); best.load_state_dict(net.state_dict())     # layers missing from the file start the same
    decay = [p for p in net.parameters() if p.dim() > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-2},
                             {"params": [p for p in net.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=a.lr)
    untested, state = False, {"lost": 0, "lr": a.lr}
    rnd, ck_path, log_path = 1, os.path.join(a.out, "ckpt.pt"), os.path.join(a.out, "log.jsonl")
    if os.path.exists(ck_path):
        s = torch.load(ck_path, map_location=dev, weights_only=True)
        net.load_state_dict(s["net"]); avg.load_state_dict(s["avg"]); best.load_state_dict(s["best"]); opt.load_state_dict(s["opt"])
        rnd, untested = s["round"] + 1, not s.get("tested", True)
        state = {"lost": s.get("lost", 0), "lr": s.get("lr", a.lr)}
        print("carrying on with round", rnd, flush=True)
    for g in opt.param_groups:
        g["lr"] = state["lr"]
    old = old_games(a.old, dev)
    starts, held = (E.load_starts(a.starts), E.load_starts(a.starts, held=True)) if a.starts else (None, None)
    sit = dict(sit=not a.no_sit, sit_gain=a.sit_gain)
    play_team = dict(sit, sims_per_s=a.rate, noise=0.25, temp_moves=24, style=1, study=a.study, study_sims=a.study_sims)
    test_team = dict(sit, sims_per_s=a.test_rate, sims=a.test_rate)

    def fairy(n, tag):
        out = {}
        for name, kw in (("real_clocks", {}), ("one_second", dict(uniform_nodes=100_000))):
            (w, l, d), _ = against_fairy(E.Net(n, dev), a.engine, a.fairy_games, 2000, test_team, check, minutes=a.minutes, **kw)
            out[name] = [w, l, d]
        print(tag, "against Fairy-Stockfish (won, lost, drawn):", out, flush=True)
        return out

    player = Player(E.Net(best, dev), dict(games=a.games, seed=1000 * rnd, minutes=a.minutes, spread=0.6, random_plies=4,
                                             start_share=a.start_share if starts else 0), play_team, a.engines, starts)
    if dev == "cuda":                # let the GPU library find its best options for the self-play batch size
        n, r = a.games // a.engines, torch.arange(8, device=dev)
        tune(True)
        for _ in range(5):
            player.eng[0].nets[0]([torch.zeros((n, 2, k), dtype=torch.int8, device=dev) for k in (64, 10, 4)]
                                  + [torch.zeros((n, 2, 2), device=dev), torch.zeros((n, 2), dtype=torch.int8, device=dev)], r, r)
        tune(False)

    def checkpoint(rnd, tested):
        save(ck_path, {"round": rnd, "tested": tested, "net": net.state_dict(), "avg": avg.state_dict(), "best": best.state_dict(), "opt": opt.state_dict(), "lost": state["lost"], "lr": state["lr"]})

    def test(rnd, info):
        """The new net against the one that plays, which it replaces if it is no worse. Runs while the next
        round is being played: the test alone keeps the GPU mostly waiting."""
        t = time.time()
        w, l, d = duel(E.Net(avg, dev), E.Net(best, dev), a.test_games, 500 + rnd, dict(sit, sims_per_s=a.duel_rate), check)
        better = w + d / 2 >= 0.5 * (w + l + d)
        info["new_vs_last"], info["kept"], info["test_sec"] = [w, l, d], better, round(time.time() - t)
        if held and a.start_test_games:
            info["from_weak_spots"] = duel(E.Net(avg, dev), E.Net(best, dev), a.start_test_games, 500 + rnd, dict(sit, sims_per_s=a.duel_rate), check, held)
        if better:
            best.load_state_dict(avg.state_dict())
        state["lost"] = 0 if better else state["lost"] + 1
        if a.patience and state["lost"] >= a.patience:
            net.load_state_dict(best.state_dict()); avg.load_state_dict(best.state_dict())
            state.update(lost=0, lr=state["lr"] / 2)
            opt.state.clear()
            for g in opt.param_groups:
                g["lr"] = state["lr"]
            info["back_to_best_lr"] = state["lr"]
        export(best, os.path.join(a.out, "best.pt"))
        checkpoint(rnd, True)
        if a.engine and a.fairy_games and a.fairy_every and rnd % a.fairy_every == 0:
            info["fairy"] = fairy(best, f"round {rnd}:")
        print("==", json.dumps(info), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(info) + "\n")

    testing = None                   # the last round's test, under way in the background
    tester = ThreadPoolExecutor(1)
    try:
        if rnd == 1 and a.engine and a.fairy_games and a.fairy_every:
            with open(log_path, "a") as f:
                f.write(json.dumps({"round": 0, "fairy": fairy(best, "start:")}) + "\n")
        if untested:
            testing = tester.submit(test, rnd - 1, {"round": rnd - 1})
        while rnd <= a.rounds and time.time() - t_start < a.hours * 3600:
            t0, info = time.time(), {"round": rnd}
            path = os.path.join(a.out, "games", f"round_{rnd:04d}.npy")
            if os.path.exists(path):                             # played before a restart
                rows = np.load(path)
            else:
                rows, done, info["play"] = player.play(a.positions, check)
                info["play"].update(moves_per_game=round(float(done["plies"].mean()), 1), by_flag=round(float((done["how"] == 1).mean()), 3),
                                    sits_per_move=round(float(done["stats"][..., 1].sum() / done["stats"][..., 0].sum()), 3),
                                    looks=round(float(rows["sims"].mean()), 1), studied=round(float((rows["sims"] >= a.min_looks).mean()), 3))
                np.save(path + ".tmp.npy", rows)
                os.replace(path + ".tmp.npy", path)
            if testing:
                testing.result()                                 # passes on anything that went wrong there
                testing = None
            info["unseen"] = judge(best, SelfRows(rows, dev), a.q_share, a.min_looks, dev)
            files = sorted(glob.glob(os.path.join(a.out, "games", "round_*[0-9].npy")))
            for f in files[:-a.window]:
                os.remove(f)
            new = SelfRows(np.concatenate([np.load(f) for f in files[-a.window:]]), dev)
            info["learn"] = learn(net, opt, avg, new, old, int(len(rows) * a.reuse / a.bs), a, dev, check)
            del new
            export(avg, os.path.join(a.out, f"net_{rnd:04d}.pt"))
            checkpoint(rnd, False)
            info["min"] = round((time.time() - t0) / 60, 1)
            testing = tester.submit(test, rnd, info)
            rnd += 1
        if testing:
            testing.result()
    except Stop:
        print("STOPPED: everything up to the last finished step is saved; run again to carry on", flush=True)
        return
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
