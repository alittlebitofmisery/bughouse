"""Plays with the one-mind net: one search over both boards at once.

The search tree holds both boards. Turns alternate between them (board 0,
board 1, board 0, ...), which matches uniform 1 s/move clocks, and a captured
piece goes straight into the partner's hand on the other board. The net
suggests the moves worth trying for whoever is to move and judges the team's
chance to win the match. With sims = 0 the net's first choice is played without any search.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter

import numpy as np
import pyffish as sf
import torch

from . import board
from .onemind import FLIP, move_index, team_view

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from onemind_net import load  # noqa: E402

_NETS: dict = {}


def _net(path):
    if path not in _NETS:
        torch.set_num_threads(1)
        _NETS[path] = load(path).float()
    return _NETS[path]


class Node:
    __slots__ = ("fens", "b", "ours", "moves", "P", "N", "W", "kids", "value", "over", "clk", "waited")

    def __init__(self, fens, b):
        self.fens, self.b = fens, b
        self.moves, self.over, self.value = [], False, 0.5


class OneMindSearch:
    def __init__(self, net_path: str, sims: int = 200, cpuct: float = 1.5, fpu: float = 0.15, temp: float = 1.0):
        self.net, self.sims, self.cpuct, self.fpu, self.temp = _net(net_path), sims, cpuct, fpu, temp

    def new(self, fens, b, clk=None):
        return Node(list(fens), b)

    @torch.no_grad()
    def evaluate(self, fens, clocks, team):
        """(policy logits for boards 0 and 1 in White's view, team's win chance)."""
        arrs = team_view(fens, clocks, team)
        pol, v, _, th = self.net(*[torch.from_numpy(np.ascontiguousarray(a))[None] for a in arrs])
        th = torch.softmax(th[0], -1).numpy()               # how long to think, per board (A, B)
        self.think = th if team == 0 else th[::-1]
        p = pol[0].numpy()
        a, b = p[0], p[1][FLIP]              # board A is upright, board B was turned round
        return ((a, b) if team == 0 else (b, a)), float(torch.sigmoid(v[0]))

    def expand(self, node, clocks, team, checked=False):
        """checked: the side to move on node.b was just put in check by the last move there."""
        fen = node.fens[node.b]
        moves = board.legal_moves(fen)
        white = board.side_to_move(fen) == "w"
        node.ours = white == (node.b == team)       # team t is White on board t
        if not moves and checked:
            node.over, node.value = True, 0.0 if node.ours else 1.0
            return node.value
        pol, node.value = self.evaluate(node.fens, clocks, team)
        if not moves:                               # stuck but not mated: this board waits
            node.moves, node.P = [None], np.ones(1)
        else:
            z = np.array([pol[node.b][move_index(m)] for m in moves], np.float64) / self.temp
            z = np.exp(z - z.max())
            node.moves, node.P = moves, z / z.sum()
        k = len(node.moves)
        node.N, node.W, node.kids = np.zeros(k), np.zeros(k), [None] * k
        return node.value

    def child(self, node, i, clocks, team, last):
        """Play move i; last[b] is True while the side to move on board b stands in check."""
        fens, mv, b = list(node.fens), node.moves[i], node.b
        if mv is not None:
            cap = board.captured_piece(fens[b], mv)
            last[b] = sf.gives_check(board.VARIANT, fens[b], [mv])
            fens[b] = board.play(fens[b], mv)
            if cap:
                fens[1 - b] = board.add_to_hand(fens[1 - b], cap)
            if last[b] and not board.legal_moves(fens[b]):      # mate ends the match at once
                n = Node(fens, 1 - b)
                n.over, n.value = True, 1.0 if node.ours else 0.0
                return n
        n = Node(fens, 1 - b)
        self.expand(n, clocks, team)
        return n

    def simulate(self, root, clocks, team):
        """One pass: follow the most promising line, add one position to the tree, update the line."""
        node, path, last = root, [], [False, False]
        while True:
            n = node.N.sum()
            q0 = (node.value if node.ours else 1 - node.value) - self.fpu
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.where(node.N > 0, node.W / node.N, q0)
            i = int(np.argmax(q + self.cpuct * node.P * math.sqrt(n + 1) / (1 + node.N)))
            path.append((node, i))
            if node.kids[i] is None:
                node.kids[i] = self.child(node, i, clocks, team, last)
                v = node.kids[i].value
                break
            node = node.kids[i]
            if node.over:
                v = node.value
                break
        for nd, j in path:
            nd.N[j] += 1
            nd.W[j] += v if nd.ours else 1 - v

    def choose(self, fens, clocks, b, team):
        """Best move on board b for `team`, whose turn it is there."""
        root = Node(list(fens), b)
        self.expand(root, clocks, team)
        if self.sims == 0 or len(root.moves) == 1:
            return root.moves[int(np.argmax(root.P))], root.value
        for _ in range(self.sims):
            self.simulate(root, clocks, team)
        j = int(np.argmax(root.N + 1e-3 * root.P))
        return root.moves[j], root.W[j] / max(1, root.N[j])


class OneMindPlayer:
    name = "planner"

    def __init__(self, seat, uniform_ms, cfg: dict):
        self.b, self.color = seat
        self.team = self.b if self.color == "w" else 1 - self.b
        self.ms = uniform_ms or 1000.0
        self.search = OneMindSearch(cfg["net"], **{k: v for k, v in cfg.items() if k != "net"})
        self.stats = Counter()

    def act(self, fen, clocks, gap, partner_fen):
        if not board.legal_moves(fen):
            self.stats["forced_sit"] += 1
            return ("sit", None, 1000.0)
        here = (clocks.me, clocks.opp) if self.color == "w" else (clocks.opp, clocks.me)
        there = (clocks.partner_opp, clocks.partner) if self.color == "w" else (clocks.partner, clocks.partner_opp)
        fens = [fen, partner_fen] if self.b == 0 else [partner_fen, fen]
        clk = [here, there] if self.b == 0 else [there, here]
        mv, _ = self.search.choose(fens, clk, self.b, self.team)
        self.stats["moves"] += 1
        return ("move", mv, self.ms)
