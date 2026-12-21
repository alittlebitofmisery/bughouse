"""A small value network for one bughouse board, pure numpy.

Reads one board plus both hands, from the side to move's point of view, and
predicts that seat's chance to win the MATCH (not just this board). The team
chooser uses it to value pieces arriving in a hand:

    gain = V(partner board + pieces) - V(partner board)

Input (778 values):
  * 768: one-hot piece planes, 12 piece kinds x 64 squares. The board is
    flipped so the side to move always plays "up" with its own pieces first.
  * 10: pieces in hand, own P N B R Q then the opponent's, divided by 4.

Network: 778 -> 256 (ReLU) -> 32 (ReLU) -> 1 (sigmoid).
"""
from __future__ import annotations

import numpy as np

PIECES = "PNBRQK"
HAND = "PNBRQ"
N_BOARD = 12 * 64
N_IN = N_BOARD + 10


def featurize(fen: str) -> tuple[list[int], np.ndarray]:
    """Active board-feature indices and the 10 hand features."""
    placement = fen.split("[")[0].split()[0]
    hand = fen[fen.index("[") + 1: fen.index("]")]
    stm = fen.split("]")[1].split()[0]
    white = stm == "w"
    idx: list[int] = []
    for r, row in enumerate(placement.split("/")):
        rank = 7 - r                      # 0 = rank 1
        f = 0
        for ch in row:
            if ch == "~":
                continue
            if ch.isdigit():
                f += int(ch)
                continue
            own = ch.isupper() == white
            rk = rank if white else 7 - rank
            kind = PIECES.index(ch.upper()) + (0 if own else 6)
            idx.append(kind * 64 + rk * 8 + f)
            f += 1
    h = np.zeros(10, dtype=np.float32)
    for ch in hand:
        if ch.upper() in HAND:
            own = ch.isupper() == white
            h[HAND.index(ch.upper()) + (0 if own else 5)] += 0.25
    return idx, h


def featurize2(fen: str, other_fen: str) -> tuple[list[int], np.ndarray]:
    """Two-board features: this board as in featurize(), then the other board
    seen from the partner of the side to move here (who plays the opposite
    colour there), then a flag for whether that partner is to move.
    Layout: 768 + 768 board planes, then 10 + 10 hand values and the flag (1557)."""
    idx, h = featurize(fen)
    stm = fen.split("]")[1].split()[0]
    partner = "b" if stm == "w" else "w"
    other_stm = other_fen.split("]")[1].split()[0]
    # Orient the other board for the partner by pretending it is their move.
    flipped = other_fen.split("]")[0] + "] " + partner + other_fen.split("]")[1][2:]
    idx2, h2 = featurize(flipped)
    flag = np.array([1.0 if other_stm == partner else 0.0], np.float32)
    return idx + [N_BOARD + i for i in idx2], np.concatenate([h, h2, flag])


N_IN2 = 2 * N_BOARD + 21


def dense(batch: list[tuple[list[int], np.ndarray]]) -> np.ndarray:
    """Dense inputs for featurize() rows (778) or featurize2() rows (1557)."""
    two = len(batch[0][1]) > 10
    nb = 2 * N_BOARD if two else N_BOARD
    x = np.zeros((len(batch), nb + len(batch[0][1])), dtype=np.float32)
    for i, (idx, h) in enumerate(batch):
        x[i, idx] = 1.0
        x[i, nb:] = h
    return x


class ValueNet:
    def __init__(self, hidden: tuple[int, int] = (256, 32), seed: int = 0, n_in: int = N_IN):
        rng = np.random.default_rng(seed)
        h1, h2 = hidden
        self.p = {
            "W1": (rng.standard_normal((n_in, h1)) * np.sqrt(2 / 40)).astype(np.float32),
            "b1": np.zeros(h1, np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2 / h1)).astype(np.float32),
            "b2": np.zeros(h2, np.float32),
            "W3": (rng.standard_normal((h2, 1)) * np.sqrt(1 / h2)).astype(np.float32),
            "b3": np.zeros(1, np.float32),
        }

    # -- inference ---------------------------------------------------------
    def forward(self, x: np.ndarray):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0)
        z3 = a2 @ p["W3"] + p["b3"]
        y = 1 / (1 + np.exp(-np.clip(z3, -30, 30)))
        return y[:, 0], (x, z1, a1, z2, a2)

    def predict_fens(self, fens: list[str]) -> np.ndarray:
        return self.forward(dense([featurize(f) for f in fens]))[0]

    @property
    def two_board(self) -> bool:
        return self.p["W1"].shape[0] == N_IN2

    def predict2(self, fen: str, other_fen: str) -> float:
        """Two-board net: chance that the side to move's team wins, given both boards."""
        return float(self.forward(dense([featurize2(fen, other_fen)]))[0][0])

    def predict(self, fen: str) -> float:
        """Chance that the side to move's team wins the match."""
        return float(self.predict_fens([fen])[0])

    # -- training ----------------------------------------------------------
    def grads(self, x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None):
        p = self.p
        y, (x, z1, a1, z2, a2) = self.forward(x)
        n = len(t)
        w = np.ones(n, np.float32) if w is None else w
        eps = 1e-6
        loss = float(-np.sum(w * (t * np.log(y + eps) + (1 - t) * np.log(1 - y + eps))) / n)
        d3 = ((y - t) * w / n)[:, None].astype(np.float32)   # dLoss/dz3 for sigmoid + BCE
        g = {"W3": a2.T @ d3, "b3": d3.sum(0)}
        d2 = (d3 @ p["W3"].T) * (z2 > 0)
        g["W2"], g["b2"] = a1.T @ d2, d2.sum(0)
        d1 = (d2 @ p["W2"].T) * (z1 > 0)
        g["W1"], g["b1"] = x.T @ d1, d1.sum(0)
        return loss, g

    def save(self, path: str) -> None:
        np.savez_compressed(path, **self.p)

    @classmethod
    def load(cls, path: str) -> "ValueNet":
        net = cls.__new__(cls)
        with np.load(path) as z:
            net.p = {k: z[k] for k in z.files}
        return net


class Adam:
    def __init__(self, params: dict, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, wd: float = 1e-5):
        self.p, self.lr, self.b1, self.b2, self.wd = params, lr, b1, b2, wd
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, g: dict) -> None:
        self.t += 1
        for k in self.p:
            gk = g[k] + self.wd * self.p[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
