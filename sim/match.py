"""Discrete-event bughouse match: planner team vs a plain fixed-budget team.

Clocks are simulated: a search of N nodes costs N / NPS seconds of clock time,
so results do not depend on how busy this machine is. Both boards run in
parallel in simulated time, captures travel to the partner's hand the moment
they happen, and a player may sit instead of moving.

Usage: python3 -I sim/match.py --engine /path/to/stockfish --games 8 --minutes 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board                                    # noqa: E402
from bughouse_bot.planner import Clocks, Planner, PlannerConfig    # noqa: E402
from bughouse_bot.uci import Engine                                # noqa: E402

NPS = 150_000
UNIFORM_MS = float(os.environ.get("BH_UNIFORM_MS", "0")) or None   # e.g. 1000: every move costs 1 s
THINK_NODES = int(os.environ.get("BH_THINK_NODES", "300000"))


class BaselinePlayer:
    """What a single-board engine does on its own: fixed share of its clock, never sits."""
    name = "baseline"

    def __init__(self, engine: Engine):
        self.engine = engine
        self.stats = Counter()

    def act(self, fen, clocks, gap, partner_fen):
        if not board.legal_moves(fen):
            self.stats["forced_sit"] += 1
            return ("sit", None, 1000.0)
        if UNIFORM_MS:
            r = self.engine.search(fen, nodes=THINK_NODES)
            self.stats["moves"] += 1
            self.stats["depth_sum"] += r.depth
            return ("move", r.bestmove, UNIFORM_MS)
        budget = max(50.0, clocks.me / 35)
        r = self.engine.search(fen, nodes=int(budget * NPS / 1000))
        self.stats["moves"] += 1
        self.stats["depth_sum"] += r.depth
        return ("move", r.bestmove, r.nodes / NPS * 1000)


class PlannerPlayer:
    name = "planner"

    def __init__(self, engine: Engine, cfg: PlannerConfig | None = None):
        flags = json.loads(os.environ.get("BH_PLANNER", "{}"))
        if UNIFORM_MS:
            flags.setdefault("uniform_move_ms", UNIFORM_MS)
            flags.setdefault("think_nodes", THINK_NODES)
        self.planner = Planner(engine, cfg or PlannerConfig(nps=NPS, **flags))
        self.stats = Counter()

    def act(self, fen, clocks, gap, partner_fen):
        p = self.planner.plan(fen, clocks, gap)
        if os.environ.get("BH_DEBUG"):
            print(f"  me {clocks.me/1000:5.1f}s opp {clocks.opp/1000:5.1f}s gap {gap} -> {p.kind}: {p.reason}", file=sys.stderr)
        cost = 0.0 if UNIFORM_MS else p.probe_nodes / NPS * 1000
        if p.kind == "sit":
            key = "stall_sit" if p.reason.startswith("stall") else ("wait_sit" if p.reason.startswith("wait") else "forced_sit")
            self.stats[key] += 1
            return ("sit", None, cost + p.sit_ms)
        if p.kind == "move":
            self.stats["moves"] += 1
            self.stats["instant"] += 1
            return ("move", p.move, UNIFORM_MS or cost)
        if self.planner.cfg.team_eval:
            mv, r, why = self.planner.team_move(fen, partner_fen, p.node_cap)
            if why.startswith("team move"):
                self.stats["team_override"] += 1
                if os.environ.get("BH_DEBUG"):
                    print("  " + why, file=sys.stderr)
            self.stats["moves"] += 1
            self.stats["depth_sum"] += r.depth
            return ("move", mv, UNIFORM_MS or cost + r.nodes / NPS * 1000)
        r = self.planner.execute(fen, p)
        self.stats["budget_nodes"] += int(p.node_cap / (1.5 if p.depth else 1))
        self.stats["used_nodes"] += r.nodes
        self.stats["moves"] += 1
        self.stats["depth_sum"] += r.depth
        return ("move", r.bestmove, UNIFORM_MS or cost + r.nodes / NPS * 1000)


def play_game(args):
    engine_path, minutes, planner_is_team0, seed = args
    random.seed(seed)
    eng = Engine(engine_path)
    eng.new_game()
    # Team 0 = white on board 0 + black on board 1. Team 1 = the other two seats.
    seats = {(0, "w"): 0, (1, "b"): 0, (0, "b"): 1, (1, "w"): 1}
    planner_team = 0 if planner_is_team0 else 1
    players = {s: (PlannerPlayer(eng) if t == planner_team else BaselinePlayer(eng)) for s, t in seats.items()}

    # A couple of random opening plies per board so games differ.
    fens = [board.START, board.START]
    for b in range(2):
        for _ in range(2):
            fens[b] = board.play(fens[b], random.choice(board.legal_moves(fens[b])))
    clock = {(b, c): minutes * 60_000.0 for b in range(2) for c in "wb"}
    now = 0.0
    turn_start = [0.0, 0.0]
    pending = [None, None]          # (time, kind, move)
    captures = [[], []]             # capture times per board
    plies = 0

    def mover(b):
        return (b, board.side_to_move(fens[b]))

    def gap_on(b):
        ts = [t for t in captures[b] if t > now - 20_000]
        if len(ts) < 2:
            return None
        return 20_000 / len(ts)

    def schedule(b):
        s = mover(b)
        opp = (b, "b" if s[1] == "w" else "w")
        partner = (1 - b, "b" if s[1] == "w" else "w")
        partner_opp = (1 - b, s[1])
        def left(x):
            return clock[x] - (now - turn_start[x[0]] if mover(x[0]) == x else 0)
        cl = Clocks(left(s), left(opp), left(partner), left(partner_opp))
        kind, mv, cost = players[s].act(fens[b], cl, gap_on(1 - b), fens[1 - b])
        pending[b] = (now + cost, kind, mv)

    schedule(0)
    schedule(1)
    result = None
    while result is None:
        # earliest event, or a flag fall if that comes first
        best = None
        for b in range(2):
            s = mover(b)
            flag_t = turn_start[b] + clock[s]
            t, kind, mv = pending[b]
            ev = (flag_t, "flag", None, b) if flag_t < t else (t, kind, mv, b)
            if best is None or ev[0] < best[0]:
                best = ev
        t, kind, mv, b = best
        now = t
        s = mover(b)
        if kind == "flag":
            result = {"loser_team": seats[s], "how": "flag", "board": b}
            break
        clock[s] -= now - turn_start[b]
        turn_start[b] = now
        if kind == "sit":
            schedule(b)
            continue
        cap = board.captured_piece(fens[b], mv)
        before = fens[b]
        fens[b] = board.play(fens[b], mv)
        plies += 1
        if cap:
            captures[b].append(now)
            fens[1 - b] = board.add_to_hand(fens[1 - b], cap)
            # A sitting player on the other board reconsiders when a piece lands.
            if pending[1 - b][1] == "sit":
                o = mover(1 - b)
                clock[o] -= now - turn_start[1 - b]
                turn_start[1 - b] = now
                schedule(1 - b)
        if board.is_mated(before, mv):
            result = {"loser_team": seats[mover(b)], "how": "mate", "board": b}
            break
        if plies > 600:
            result = {"loser_team": None, "how": "ply cap", "board": None}
            break
        schedule(b)

    eng.close()
    stats = {"planner": Counter(), "baseline": Counter()}
    for p in players.values():
        stats[p.name].update(p.stats)
    winner = None if result["loser_team"] is None else ("planner" if result["loser_team"] != planner_team else "baseline")
    end_clocks = {f"{'planner' if seats[k] == planner_team else 'baseline'}_{k[0]}{k[1]}": round(v / 1000, 1) for k, v in clock.items()}
    return {"winner": winner, "end_clocks": end_clocks, "how": result["how"], "plies": plies, "sim_seconds": round(now / 1000, 1),
            "stats": {k: dict(v) for k, v in stats.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # each opening is played twice, once from each side
    jobs = [(a.engine, a.minutes, g % 2 == 0, 1000 + g // 2) for g in range(a.games)]
    with Pool(a.procs) as pool:
        games = pool.map(play_game, jobs)
    tally = Counter(g["winner"] or "draw" for g in games)
    how = Counter(f'{g["winner"] or "draw"} by {g["how"]}' for g in games)
    agg = {"planner": Counter(), "baseline": Counter()}
    for g in games:
        for k, v in g["stats"].items():
            agg[k].update(v)
    summary = {"games": len(games), "tally": dict(tally), "how": dict(how),
               "avg_depth": {k: round(v["depth_sum"] / max(1, v["moves"] - v.get("instant", 0)), 1) for k, v in agg.items()},
               "totals": {k: dict(v) for k, v in agg.items()}, "per_game": games}
    print(json.dumps({k: summary[k] for k in ("games", "tally", "how", "avg_depth", "totals")}, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
