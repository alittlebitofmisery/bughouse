"""Python side of the C++ game player: builds it, and answers its questions with nets on the GPU (or CPU)."""
from __future__ import annotations

import ctypes as C
import functools
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from onemind_net import load  # noqa: E402

TEAM = dict(external=0, net=0, timed=1, sims=200, sims_per_s=200, moves_to_go=35, sit=1, cpuct=1.5, fpu=0.15,
            noise=0, noise_alpha=10, temp_moves=0, temp=1, style=0, sit_gain=0.02, study=0, study_sims=0)
GAME = dict(games=1, seed=1, minutes=1, spread=0, random_plies=2, max_games=0, paired=0, record=0, ply_cap=600, start_share=0)
TOP = 24
ROW = np.dtype([("sq", "i1", (2, 64)), ("hand", "i1", (2, 10)), ("castle", "i1", (2, 4)), ("white", "i1", 2), ("mover", "i1"),
                ("kind", "i1"), ("played", "i2"), ("sims", "i2"), ("idx", "i2", TOP), ("clock", "f4", (2, 2)), ("prob", "f4", TOP),
                ("think", "f4", 4), ("q", "f4"), ("result", "f4"), ("spent", "f4"), ("game", "i4")], align=True)
DONE = np.dtype([("game", "i4"), ("winner", "i4"), ("how", "i4"), ("plies", "i4"), ("swap", "i4"), ("ms", "f4"), ("stats", "i4", (2, 8))])
HOW = ("mate", "flag", "ply cap")
STATS = ("moves", "sits", "forced_sits", "instant", "long", "sims", "think_ms")


def cores() -> int:
    """Cores this machine may really use: rented containers often show the whole host's."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            if quota > 0:
                n = min(n, max(1, round(quota / int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read()))))
        except (OSError, ValueError):
            pass
    return min(n, int(os.environ.get("BH_CORES", n)))


@functools.lru_cache(None)                       # one version per process, even if the code is edited meanwhile
def library():
    """Compiles the C++ code when it or the machine changed, and loads it."""
    src = [os.path.join(HERE, f) for f in ("rules.h", "selfplay.cpp")]
    flags = subprocess.run(["g++", "-march=native", "-Q", "--help=target"], capture_output=True).stdout
    key = hashlib.sha256(b"".join(open(f, "rb").read() for f in src) + flags).hexdigest()[:12]
    so = os.path.join(HERE, "build", f"libbughouse-{key}.so")
    if not os.path.exists(so):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        tmp = f"{so}.{os.getpid()}"
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-pthread", "-o", tmp, src[1]], check=True)
        os.replace(tmp, so)
    lib = C.CDLL(so)
    lib.bh_new.restype = lib.bh_one.restype = C.c_void_p
    assert lib.bh_row_size() == ROW.itemsize and lib.bh_done_size() == DONE.itemsize
    assert lib.bh_cfg_size() == len(GAME) + 2 * len(TEAM)
    return lib


def pack(defaults, given):
    bad = set(given) - set(defaults)
    if bad:
        raise ValueError(f"unknown settings {sorted(bad)}")
    return np.array([float(given.get(k, v)) for k, v in defaults.items()], np.float64)


def load_starts(path, held=False):
    """Positions for games to begin from (train/weak_spots.py makes the file): fens and clocks in ms.
    held: the ones kept out of training, for tests."""
    with gzip.open(path, "rt") as f:
        x = [r for r in map(json.loads, f) if r["held"] == held]
    return [r["fens"][0] + "\n" + r["fens"][1] for r in x], np.array([r["clock"] for r in x], np.float64) * 1000


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


class Net:
    """A one-mind net ready to answer batches; returns only the numbers of the listed moves."""

    def __init__(self, path, dev):
        self.dev = dev
        self.net = path if isinstance(path, torch.nn.Module) else load(path, dev)
        self.net = self.net.float().eval()
        if dev == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def __call__(self, inp, row, idx):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev == "cuda"):
            pol, v, _, th = self.net(*inp)
        return pol.reshape(-1)[row * (2 * pol.shape[-1]) + idx].float(), v.float(), th.float()


class Engine:
    """games: settings from GAME; teams: two dicts of settings from TEAM; starts: what `load_starts` gives,
    for the `start_share` of games that begin from one of them."""

    def __init__(self, nets, games: dict, teams, threads=None, starts=None):
        self.lib, self.nets = library(), nets
        cfg = np.concatenate([pack(GAME, games), pack(TEAM, teams[0]), pack(TEAM, teams[1])])
        self.h = C.c_void_p(self.lib.bh_new(ptr(cfg), threads or cores()))
        if starts:
            fens, clocks = np.array([f.encode() for f in starts[0]], "S256"), np.ascontiguousarray(starts[1], np.float64)
            assert self.lib.bh_starts(self.h, len(fens), ptr(fens), ptr(clocks)), "no usable start position"
        self.dev = nets[0].dev if nets else "cpu"
        n = self.n = int(cfg[0])
        self.cap = n * 400
        pin = self.dev == "cuda"
        def buf(shape, ty):
            return torch.zeros(shape, dtype=ty, pin_memory=pin)
        self.inp = [buf((n, 2, 64), torch.int8), buf((n, 2, 10), torch.int8), buf((n, 2, 4), torch.int8), buf((n, 2, 2), torch.float32), buf((n, 2), torch.int8)]
        self.net_id, self.row, self.idx = buf(n, torch.int32), buf(self.cap, torch.int32), buf(self.cap, torch.int32)
        self.logits, self.value, self.think = buf(self.cap, torch.float32), buf(n, torch.float32), buf((n, 2, 4), torch.float32)
        self.asked = 0

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.bh_free(self.h)

    def step(self) -> int:
        """Moves every game on to its next question and has the nets answer them. Returns how many there were."""
        sq, hand, castle, clock, tm = (ptr(t.numpy()) for t in self.inp)
        m = C.c_int()
        n = self.lib.bh_step(self.h, *(ptr(t.numpy()) for t in (self.logits, self.value, self.think)), sq, hand, castle, tm, clock,
                             *(ptr(t.numpy()) for t in (self.net_id, self.row, self.idx)), self.cap, C.byref(m))
        if n < 0:
            raise RuntimeError("move buffer too small")
        m = m.value
        if n == 0:
            return 0
        inp = [t[:n].to(self.dev, non_blocking=True) for t in self.inp]
        row, idx = (t[:m].to(self.dev, non_blocking=True).long() for t in (self.row, self.idx))
        ids = self.net_id[:n].numpy()
        used = np.unique(ids)
        if len(used) == 1:
            lo, v, th = self.nets[used[0]](inp, row, idx)
        else:                                          # two nets playing each other: each answers its own rows
            lo, v, th = (torch.empty(shape, device=self.dev) for shape in (m, n, (n, 2, 4)))
            owner = ids[self.row[:m].numpy()]
            for k in used:
                mine, moves = np.flatnonzero(ids == k), np.flatnonzero(owner == k)
                new = np.zeros(n, np.int64)
                new[mine] = np.arange(len(mine))
                new = torch.from_numpy(new[self.row[:m].numpy()[moves]]).to(self.dev)
                mine, moves = torch.from_numpy(mine).to(self.dev), torch.from_numpy(moves).to(self.dev)
                lo[moves], v[mine], th[mine] = self.nets[k]([t[mine] for t in inp], new, idx[moves])
        for mem, x in ((self.logits[:m], lo), (self.value[:n], v), (self.think[:n], th)):
            mem.copy_(x, non_blocking=True)
        if self.dev == "cuda":
            ev = torch.cuda.Event()                    # wait for this batch only, not the other thread's
            ev.record()
            ev.synchronize()
        self.asked += n
        return n

    def outside(self):
        """Positions waiting for an outside player: (game, board, fen, partner's fen, four clocks)."""
        g, b = np.zeros(self.n, np.int32), np.zeros(self.n, np.int32)
        f, c = np.zeros((self.n, 256), "S1"), np.zeros((self.n, 4))
        k = self.lib.bh_outside(self.h, ptr(g), ptr(b), ptr(f), ptr(c))
        out = []
        for i in range(k):
            a, p = f[i].tobytes().split(b"\0")[0].decode().split("\n")
            out.append((int(g[i]), int(b[i]), a, p, c[i].tolist()))
        return out

    def answer(self, game, move, ms):
        if not self.lib.bh_answer(self.h, game, move.encode(), C.c_double(ms)):
            raise ValueError(f"illegal move {move}")

    def live(self):
        return self.lib.bh_live(self.h)

    def rows_ready(self):
        return self.lib.bh_rows(self.h)

    def take(self):
        """Finished games since the last call: (positions, games)."""
        r, d = np.zeros(self.lib.bh_rows(self.h), ROW), np.zeros(self.lib.bh_dones(self.h), DONE)
        self.lib.bh_take(self.h, ptr(r), ptr(d))
        return r, d
