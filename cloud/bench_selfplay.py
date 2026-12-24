"""How fast this machine plays self-play games: the net alone, then the whole player at several sizes."""
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "train"), os.path.join(ROOT, "cpp")]
import engine as E  # noqa: E402
import selfplay_loop as L  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = E.Net(os.path.join(ROOT, "models", "onemind_clock.pt"), dev)
print(torch.cuda.get_device_name(0) if dev == "cuda" else "CPU only", "|", E.cores(), "of", os.cpu_count(), "cores")
sizes = [int(x) for x in sys.argv[1:]] or [1024, 2048, 4096, 8192]
for n in sizes:
    x = [torch.zeros((n, 2, k), dtype=torch.int8, device=dev) for k in (64, 10, 4)] + [torch.full((n, 2, 2), 3e4, device=dev), torch.ones((n, 2), dtype=torch.int8, device=dev)]
    r = torch.arange(n, device=dev).repeat_interleave(40)
    for phase in ("warm-up", "timed"):
        t, k = time.time(), 0
        while time.time() - t < (2 if phase == "warm-up" else 4):
            net(x, r, r * 0)[0][0].item()
            k += 1
        sec = time.time() - t
    print(f"net alone, {n} at a time: {n * k / sec:,.0f} positions/s", flush=True)
for n in sizes:
    p = L.Player(net, dict(games=2 * n, seed=1, spread=0.6, random_plies=4), dict(sims_per_s=60, noise=0.25, temp_moves=24, style=1, study=0.25, study_sims=128), 2)
    end = [0.0]
    def until():
        if time.time() > end[0]:
            raise L.Stop
    for sec in (5, 20):
        end[0], a, t = time.time() + sec, sum(e.asked for e in p.eng), time.time()
        try:
            p.play(10 ** 9, until)
        except L.Stop:
            pass
        rate = (sum(e.asked for e in p.eng) - a) / (time.time() - t)
    print(f"self-play, {2 * n} games at once: {rate:,.0f} positions/s", flush=True)
    del p
