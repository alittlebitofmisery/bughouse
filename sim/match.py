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
from bughouse_bot.team import BrainConfig, TeamBrain              # noqa: E402
from bughouse_bot.uci import Engine                                # noqa: E402

NPS = float(os.environ.get("BH_NPS", "150000"))     # engine nodes that cost one second of clock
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
            self.last_score = r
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

    def __init__(self, engine: Engine, flags: dict, seat, signals: dict, brain=None):
        flags = dict(flags)
        flags.pop("brain", None)
        brain_flags = flags.pop("brain_cfg", {})
        f7 = flags.pop("f7_plan", None)
        self.trade_ask = int(flags.pop("trade_ask_moves", 20))
        self.trade_left = 0
        self.plan_f7 = None
        if f7 and seat[1] == "w":
            from bughouse_bot.opening import F7Plan
            self.plan_f7 = F7Plan(engine, **(f7 if isinstance(f7, dict) else {}))
        self.brain = brain
        self.seat, self.signals = seat, signals
        self.partner_seat = (1 - seat[0], "b" if seat[1] == "w" else "w")
        if UNIFORM_MS:
            flags.setdefault("uniform_move_ms", UNIFORM_MS)
            flags.setdefault("think_nodes", THINK_NODES)
        self.planner = Planner(engine, PlannerConfig(nps=NPS, **flags))
        self.stats = Counter()

    def act(self, fen, clocks, gap, partner_fen):
        cfg = self.planner.cfg
        partner_wp = None
        if cfg.stall_needs_hope > 0 or cfg.sit_when_partner_wins > 0:
            partner_wp = self.planner._partner_wp(partner_fen, self.partner_seat[1])
        p = self.planner.plan(fen, clocks, gap, partner_wp)
        # Partner signal: what we are sitting for (cleared once we move).
        self.signals[self.seat] = p.need if (cfg.use_signals and (p.kind == "sit" or cfg.broadcast_need)) else None
        if p.need and cfg.broadcast_need and p.kind != "sit":
            self.stats["need_broadcast"] += 1
        if p.need and p.kind == "sit":
            self.stats["signals_sent"] += 1
        if self.trade_left > 0 and p.kind != "sit":
            self.signals[self.seat] = "TRADE"     # after a sacrifice: ask the partner for pieces
            self.trade_left -= 1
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
        if self.plan_f7 is not None and p.kind == "search":
            mv = self.plan_f7.move(fen)
            if mv:
                self.stats["plan_" + mv] += 1
                if mv == "c4f7":
                    self.trade_left = self.trade_ask
                self.stats["moves"] += 1
                return ("move", mv, UNIFORM_MS or cost)
        if self.brain is not None:
            need = self.signals.get(self.partner_seat) if cfg.use_signals else None
            mv, why = self.brain.decide(fen, partner_fen, need)
            if need and why.startswith("team move"):
                self.stats["need_override"] += 1
            if why.startswith("one-mind"):
                self.stats["one_mind"] = self.stats.get("one_mind", 0) + 1
            if why.startswith("joint plan") or why.startswith("team move") or why.startswith("one-mind"):
                self.stats["team_override"] += 1
                if os.environ.get("BH_DEBUG"):
                    print("  " + why, file=sys.stderr)
            self.stats["moves"] += 1
            return ("move", mv, UNIFORM_MS or cost)
        if self.planner.cfg.team_eval:
            need = self.signals.get(self.partner_seat) if cfg.use_signals else None
            mv, r, why = self.planner.team_move(fen, partner_fen, p.node_cap, need)
            if "team move" in why:
                if need:
                    self.stats["need_override"] += 1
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


def start_clocks(minutes: float, rng: random.Random) -> dict:
    """Clock time each seat starts with. BH_CLOCK_SPREAD (0-1) makes them uneven, as in the
    middle of a real game: each seat keeps a random part of its time, down to 1 - spread."""
    spread = float(os.environ.get("BH_CLOCK_SPREAD", "0"))
    return {(b, c): minutes * 60_000.0 * (1 - spread * rng.random()) for b in range(2) for c in "wb"}


def play_game(args):
    engine_path, minutes, planner_is_team0, seed, flags = args[:5]
    opp_flags = args[5] if len(args) > 5 else None   # None = plain Fairy-Stockfish opponents
    random.seed(seed)
    eng = Engine(engine_path)
    eng.new_game()
    # Team 0 = white on board 0 + black on board 1. Team 1 = the other two seats.
    seats = {(0, "w"): 0, (1, "b"): 0, (0, "b"): 1, (1, "w"): 1}
    planner_team = 0 if planner_is_team0 else 1
    log_dir = os.environ.get("BH_LOG_DIR")
    log_positions = [] if log_dir else None
    signals: dict = {}
    def make_brain(fl):
        if not fl.get("brain"):
            return None
        cfg = dict(fl.get("brain_cfg", {}))
        cfg.setdefault("budget", THINK_NODES)   # search as deep as the plain engine
        return TeamBrain(eng, BrainConfig(**cfg))
    if flags.get("onemind"):                # one-mind net plays both seats: {"onemind": {"net": path, "sims": 200}}
        from bughouse_bot.onemind_player import OneMindPlayer
    brain = make_brain(flags)
    if os.environ.get("BH_ALL_BASELINE"):   # data generation: plain engine on all four seats
        players = {s: BaselinePlayer(eng) for s, t in seats.items() if t == planner_team}
    elif os.environ.get("BH_TIMED_GEN"):    # data generation with real clocks: random time styles on every seat
        from bughouse_bot.timed import StylePlayer
        players = {s: StylePlayer(eng, s, NPS, random.Random(seed * 4 + 2 * s[0] + (s[1] == "w"))) for s in seats}
    elif flags.get("onemind") and flags["onemind"].get("timed"):
        from bughouse_bot.timed import TimedOneMindPlayer
        players = {s: TimedOneMindPlayer(s, flags["onemind"]) for s, t in seats.items() if t == planner_team}
    elif flags.get("onemind"):
        players = {s: OneMindPlayer(s, UNIFORM_MS, flags["onemind"]) for s, t in seats.items() if t == planner_team}
    else:
        players = {s: PlannerPlayer(eng, flags, s, signals, brain) for s, t in seats.items() if t == planner_team}
    if os.environ.get("BH_TIMED_GEN"):
        pass
    elif opp_flags is None:
        players.update({s: BaselinePlayer(eng) for s, t in seats.items() if t != planner_team})
    else:
        opp_brain, opp_signals = make_brain(opp_flags), {}
        players.update({s: PlannerPlayer(eng, opp_flags, s, opp_signals, opp_brain)
                        for s, t in seats.items() if t != planner_team})

    # A couple of random opening plies per board so games differ.
    fens = [board.START, board.START]
    start_line = os.environ.get("BH_START_LINE")   # e.g. "e2e4 e7e5": played on the planner team's white board
    start_both = bool(os.environ.get("BH_START_BOTH"))  # ...or on both boards, followed by the random plies
    for b in range(2):
        if start_line and (start_both or b == (0 if planner_team == 0 else 1)):
            for mv in start_line.split():
                fens[b] = board.play(fens[b], mv)
            if not start_both:
                continue
        for _ in range(int(os.environ.get("BH_RANDOM_PLIES", "2"))):
            fens[b] = board.play(fens[b], random.choice(board.legal_moves(fens[b])))
    clock = start_clocks(minutes, random.Random(seed + 77))
    timed_log = log_positions is not None and not UNIFORM_MS
    decided = [None, None]          # what the player to move saw when it decided (real-clock logs)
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
        waits = pending[1 - b] is not None and pending[1 - b][1] == "sit" and mover(1 - b) == partner
        cl = Clocks(left(s), left(opp), left(partner), left(partner_opp), waits)
        kind, mv, cost = players[s].act(fens[b], cl, gap_on(1 - b), fens[1 - b])
        pending[b] = (now + cost, kind, mv)
        if timed_log:
            last = getattr(players[s], "last_score", None)
            decided[b] = {"fen": fens[b], "pfen": fens[1 - b], "team": seats[s], "d": round(now), "kind": kind,
                          "clk": [[round(left((x, c))) for c in "wb"] for x in range(2)], "spent": round(cost),
                          "move": mv, "cp": None if last is None else last.cp, "mate": None if last is None else last.mate}
            if kind == "sit":
                log_positions.append(dict(decided[b], t=round(now)))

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
        if timed_log:
            log_positions.append(dict(decided[b], t=round(now)))
        elif log_positions is not None:
            last = getattr(players[s], "last_score", None)
            log_positions.append({"fen": fens[b], "pfen": fens[1 - b], "team": seats[s], "t": round(now),
                                  "cp": None if last is None else last.cp,
                                  "mate": None if last is None else last.mate})
            if hasattr(players[s], "last_score"):
                players[s].last_score = None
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
    if log_positions is not None:
        loser = result["loser_team"]
        with open(os.path.join(log_dir, f"game_{seed}_{int(planner_is_team0)}.jsonl"), "w") as f:
            for row in log_positions:
                row["result"] = 0.5 if loser is None else (0.0 if row["team"] == loser else 1.0)
                f.write(json.dumps(row) + "\n")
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
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    # each opening is played twice, once from each side
    flags = json.loads(os.environ.get("BH_PLANNER", "{}"))
    # BH_OPP_PLANNER: the other team is a planner too (self-play), else plain Fairy-Stockfish.
    opp = os.environ.get("BH_OPP_PLANNER")
    opp_flags = json.loads(opp) if opp else None
    jobs = [(a.engine, a.minutes, g % 2 == 0, a.seed + g // 2, flags, opp_flags) for g in range(a.games)]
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
