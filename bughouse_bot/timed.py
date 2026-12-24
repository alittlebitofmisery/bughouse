"""Players that decide how long to spend on each move, for games with real clocks.

StylePlayer: Fairy-Stockfish with a random time style (fast or slow, how often it
plays instantly, thinks long or sits). Used to record varied training games.

TimedOneMindPlayer: the one-mind net. Its search tree carries all four clocks, and
"wait" is one of the choices on every board, so sitting is judged like any move.
How long it searches is set by its clock, by how clear the best move already is,
and by the net's own guess at how much time the position deserves.
"""
from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np
import pyffish as sf

from . import board
from .onemind_player import OneMindSearch

INSTANT, NORMAL, LONG, SIT = 0, 1, 2, 3
MIN_MOVE_MS = 100.0             # the least a move can cost


class StylePlayer:
    name = "baseline"

    def __init__(self, engine, seat, nps: float, rng: random.Random):
        self.engine, self.nps, self.rng = engine, nps, rng
        self.moves_to_go = rng.uniform(18, 60)
        self.p_instant = rng.choice((0.05, 0.15, 0.35))
        self.p_long = rng.choice((0.0, 0.05, 0.15))
        self.p_stall = rng.choice((0.0, 0.6, 0.95))      # sits when lost, if the clocks allow
        self.p_idle = rng.choice((0.0, 0.01, 0.04))      # sits for no good reason, so the net sees what it costs
        self.last_score, self.score, self.stats = None, None, Counter()

    def act(self, fen, clocks, gap, partner_fen):
        self.last_score = None
        if not board.legal_moves(fen):
            return ("sit", None, 1000.0)
        rng = self.rng
        probe = self.engine.search(fen, nodes=300)
        lost = (probe.mate or 0) < 0 or (probe.cp is not None and probe.cp <= -700)
        # Sitting burns my clock against the clock of my partner's opponent, who can sit back.
        lead = clocks.me - clocks.partner_opp
        if lost and lead > 1500 and clocks.me > 3000 and rng.random() < self.p_stall:
            return ("sit", None, min(1000.0, lead))
        if clocks.me > 5000 and rng.random() < self.p_idle:
            return ("sit", None, rng.uniform(500, 3000))
        budget = clocks.me / self.moves_to_go
        r = rng.random()
        if clocks.me < 3000 or r < self.p_instant:
            budget = MIN_MOVE_MS
        elif r > 1 - self.p_long:
            budget *= 4
        budget = max(MIN_MOVE_MS, min(budget, clocks.me * 0.3))
        res = self.engine.search(fen, nodes=max(300, int(budget * self.nps / 1000)))
        self.last_score = res
        return ("move", res.bestmove, budget)


class TimedSearch(OneMindSearch):
    """OneMindSearch with clocks in the tree and waiting as a choice. A clock that runs out loses."""

    @staticmethod
    def step_ms(ms: float) -> float:
        """How long a move (or a wait) is taken to last inside the tree."""
        return min(1500.0, max(MIN_MOVE_MS, ms / 35))

    def new(self, fens, b, clk):
        n = super().new(fens, b)
        n.clk, n.waited = clk, None                       # waited: the team that sat to get here, as `ours`
        return n

    def expand(self, node, clocks, team, checked=False):
        v = super().expand(node, node.clk, team, checked)
        if node.over or node.moves == [None] or node.waited == node.ours:
            return v                                      # the partner sits: sitting too changes nothing
        p = float(self.think[node.b][SIT])                # the net's own guess that this is a time to sit
        node.moves = node.moves + [None]
        node.P = np.append(node.P * (1 - p), p)
        node.N, node.W, node.kids = np.append(node.N, 0), np.append(node.W, 0), node.kids + [None]
        return v

    def child(self, node, i, clocks, team, last):
        b = node.b
        side = 0 if board.side_to_move(node.fens[b]) == "w" else 1
        clk = [list(node.clk[0]), list(node.clk[1])]
        clk[b][side] -= self.step_ms(clk[b][side])
        if clk[b][side] <= 0:
            n = self.new(node.fens, 1 - b, clk)
            n.over, n.value = True, 0.0 if node.ours else 1.0
            return n
        return self.play(node, i, clk, team, last)

    def play(self, node, i, clk, team, last):
        fens, mv, b = list(node.fens), node.moves[i], node.b
        if mv is not None:
            cap = board.captured_piece(fens[b], mv)
            check = sf.gives_check(board.VARIANT, fens[b], [mv])
            fens[b] = board.play(fens[b], mv)
            if cap:
                fens[1 - b] = board.add_to_hand(fens[1 - b], cap)
            if check and not board.legal_moves(fens[b]):
                n = self.new(fens, 1 - b, clk)
                n.over, n.value = True, 1.0 if node.ours else 0.0
                return n
        n = self.new(fens, 1 - b, clk)
        n.waited = node.ours if mv is None else None
        self.expand(n, clk, team)
        return n


class TimedOneMindPlayer:
    name = "planner"

    def __init__(self, seat, cfg: dict):
        self.b, self.color = seat
        self.team = self.b if self.color == "w" else 1 - self.b
        self.sims_per_s = cfg.get("sims_per_s", 200)      # what one second of clock buys
        self.moves_to_go = cfg.get("moves_to_go", 35)
        self.sit = cfg.get("sit", True)
        self.sit_gain = cfg.get("sit_gain", 0.02)         # sit only if it looks this much better than the best move
        self.search = TimedSearch(cfg["net"], sims=0)
        self.stats = Counter()

    def act(self, fen, clocks, gap, partner_fen):
        if not board.legal_moves(fen):
            self.stats["forced_sit"] += 1
            return ("sit", None, 500.0)
        here = [clocks.me, clocks.opp] if self.color == "w" else [clocks.opp, clocks.me]
        there = [clocks.partner_opp, clocks.partner] if self.color == "w" else [clocks.partner, clocks.partner_opp]
        fens = [fen, partner_fen] if self.b == 0 else [partner_fen, fen]
        clk = [here, there] if self.b == 0 else [there, here]
        s = self.search
        root = s.new(fens, self.b, clk)
        root.waited = True if clocks.partner_sits else None
        s.expand(root, clk, self.team)
        want = s.think[self.b]                            # instant / normal / long / sit
        if not self.sit and root.moves[-1] is None:
            root.P[-1] = 0.0
        ms = lambda sims: MIN_MOVE_MS + sims * 1000 / self.sims_per_s
        normal = max(0.0, clocks.me / self.moves_to_go - MIN_MOVE_MS)
        cap = min(clocks.me * 0.2, normal * (1 + 2 * (want[LONG] > want[NORMAL])))
        done = 0

        def run(until_ms):
            nonlocal done
            target = int(max(0.0, until_ms) * self.sims_per_s / 1000)
            while done < target:
                s.simulate(root, clk, self.team)
                done += 1

        run(min(100.0, cap))
        clear = root.N.max() > 0.85 * max(1, root.N.sum()) or root.P.max() > 0.9
        kind = "instant"
        if done and not (clear or want[INSTANT] > 0.6):
            run(normal)
            kind = "normal"
            top = np.sort(root.N)[-2:]
            if len(top) == 2 and top[0] > 0.6 * top[1] and cap > normal:
                run(cap)                                  # still undecided, and worth the time
                kind = "long"
        j = int(np.argmax(root.N + 1e-3 * root.P))
        mv = root.moves[j]
        spent = ms(done)
        if mv is None:
            k = next(k for k in np.argsort(-(root.N + 1e-3 * root.P)) if root.moves[k] is not None)
            pays = root.N[j] and root.N[k] and root.W[j] / root.N[j] >= root.W[k] / root.N[k] + self.sit_gain
            if self.sit and clocks.me > 2000 and pays:
                self.stats["chosen_sit"] += 1
                return ("sit", None, max(spent, 500.0))
            mv = root.moves[k]
        self.stats["moves"] += 1
        self.stats[kind] += 1
        self.stats["think_ms"] += int(spent)
        return ("move", mv, spent)
