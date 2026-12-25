"""What the original net and search say about positions from real self-play games, for check_net.js to compare with.

    python3 play/test/reference.py GAME.json... > ref.json
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "cpp"), os.path.join(ROOT, "train")]
import ctypes as C  # noqa: E402

import engine as E  # noqa: E402
from onemind_net import load  # noqa: E402

lib, net = E.library(), load(os.path.join(ROOT, os.environ.get("NET", "models/onemind_selfplay3.pt"))).float()


@torch.inference_mode()
def search(fens, clk, b, cfg):
    h = C.c_void_p(lib.bh_one(fens[0].encode(), fens[1].encode(), E.ptr(np.array(clk, np.float64)), b, 0, E.ptr(E.pack(E.TEAM, cfg))))
    first = None
    while True:
        sq, hand, castle, tm = (np.zeros(s, np.int8) for s in ((1, 2, 64), (1, 2, 10), (1, 2, 4), (1, 2)))
        clock, idx = np.zeros((1, 2, 2), np.float32), np.zeros(1000, np.int32)
        k = lib.bh_one_ask(h, *map(E.ptr, (sq, hand, castle, tm, clock, idx)))
        pol, v, _, th = net(*map(torch.from_numpy, (sq, hand, castle, clock, tm)))
        lo = np.ascontiguousarray(pol.reshape(-1).numpy()[idx[:k]])
        first = first or float(torch.sigmoid(v[0]))
        if not lib.bh_one_tell(h, E.ptr(lo), C.c_float(float(v[0])), E.ptr(np.ascontiguousarray(torch.softmax(th[0], -1).numpy()))):
            break
    out, kind = C.create_string_buffer(100000), C.c_int()
    done = lib.bh_one_result(h, out, C.byref(kind))
    lib.bh_one_free(h)
    looks = {m.rsplit(":", 1)[0]: int(m.rsplit(":", 1)[1]) for m in out.value.decode().split()}
    return {"done": done, "first": first, "looks": {m: n for m, n in looks.items() if n}}


cases = []
for path in sys.argv[1:]:
    g = json.load(open(path))
    for m in g["moves"][3:-2:9]:
        b = m["board"]
        clk = m["clocks_ms"]
        for timed in (0, 1):
            cfg = dict(timed=timed, sims=60, sims_per_s=100)
            cases.append(dict(fens=m["fens"], clk=[clk[0][0], clk[0][1], clk[1][0], clk[1][1]], b=b, timed=timed, **search(m["fens"], clk, b, cfg)))
json.dump(cases, sys.stdout)
