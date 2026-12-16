"""Opening plans.

F7Plan: as white after 1.e4 e5, develop the bishop to c4 and sacrifice it on
f7 with check (Bxf7+), then ask the partner for trades so pieces arrive to
drop on the exposed king (a knight on g5 with check is the usual follow-up).

Each step is played only when the engine rates it within `tol_cp` of its best
move, so the plan never throws away more than that.
"""
from __future__ import annotations

from . import board
from .uci import Engine


def _piece_at(fen: str, sq: str) -> str | None:
    rows = fen.split("[")[0].split()[0].split("/")
    file, rank = "abcdefgh".index(sq[0]), int(sq[1])
    row = rows[8 - rank].replace("~", "")
    c = 0
    for ch in row:
        if ch.isdigit():
            c += int(ch)
        else:
            if c == file:
                return ch
            c += 1
        if c > file:
            return None
    return None


class F7Plan:
    def __init__(self, engine: Engine, tol_cp: int = 100, nodes: int = 300_000, max_move: int = 10):
        self.engine, self.tol_cp, self.nodes, self.max_move = engine, tol_cp, nodes, max_move

    def candidates(self, fen: str) -> list[str]:
        if board.side_to_move(fen) != "w":
            return []
        move_no = fen.split()[-1]
        if not move_no.isdigit() or int(move_no) > self.max_move:
            return []
        legal = set(board.legal_moves(fen))
        out = []
        if "c4f7" in legal and _piece_at(fen, "c4") == "B" and _piece_at(fen, "f7") == "p":
            out.append("c4f7")
        if ("f1c4" in legal and _piece_at(fen, "e4") == "P" and _piece_at(fen, "e5") == "p"
                and _piece_at(fen, "f7") == "p"):
            out.append("f1c4")
        return out

    def move(self, fen: str) -> str | None:
        cands = self.candidates(fen)
        if not cands:
            return None
        lines = self.engine.search_multipv(fen, 8, self.nodes)

        def score(r):
            if r.mate is not None:
                return 100_000 if r.mate > 0 else -100_000
            return r.cp or 0
        scores = {pv.split()[0]: score(r) for pv, r in lines}
        if not scores:
            return None
        best = max(scores.values())
        for c in cands:
            if c in scores and best - scores[c] <= self.tol_cp:
                return c
        return None
