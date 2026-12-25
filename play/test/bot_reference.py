"""What the Python bot plays in positions from real games:  python3 play/test/bot_reference.py ENGINE GAME.json... > bot.json"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bughouse_bot import board  # noqa: E402
from bughouse_bot.planner import Clocks, Planner, PlannerConfig  # noqa: E402
from bughouse_bot.team import BrainConfig, TeamBrain  # noqa: E402
from bughouse_bot.uci import Engine  # noqa: E402

out, eng = [], Engine(sys.argv[1])
for path in sys.argv[2:]:
    for i, m in enumerate(json.load(open(path))["moves"][4:-2:5]):
        fen, pfen = m["fens"][m["board"]], m["fens"][1 - m["board"]]
        if not board.legal_moves(fen):
            continue
        eng.new_game()
        # need_sit_ms=0: hints always name a move, so compare the move it plays once it stops waiting
        p = Planner(eng, PlannerConfig(uniform_move_ms=1000, broadcast_need=True, use_signals=True, need_probe_nodes=15000, need_order="PNBRQ"))
        brain = TeamBrain(eng, BrainConfig(version=2, judge="material", exposure_k={"Q": 0.7}, budget=300000, need_bonus=0.3))
        plan = p.plan(fen, Clocks(60000, 60000, 60000, 60000))
        need = [None, "N", "Q", "P"][i % 4]
        move, why = (plan.move, plan.reason) if plan.kind == "move" else brain.decide(fen, pfen, need)
        out.append(dict(fen=fen, pfen=pfen, need=need, move=move, why=why))
json.dump(out, sys.stdout)
