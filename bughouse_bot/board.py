"""Two-board bookkeeping on top of pyffish (Fairy-Stockfish's Python bindings).

pyffish knows the rules of one bughouse board. This module adds the part that
links the boards: a captured piece goes to the capturer's partner, and a
promoted piece goes back as a pawn.
"""
from __future__ import annotations

import pyffish as sf

VARIANT = "bughouse"
START = sf.start_fen(VARIANT)


def _board_map(fen: str) -> dict[str, str]:
    """square -> piece letter, with '~' kept for promoted pieces."""
    placement = fen.split("[")[0].split()[0]
    out: dict[str, str] = {}
    for r, row in enumerate(placement.split("/")):
        rank = 8 - r
        f = 0
        i = 0
        while i < len(row):
            ch = row[i]
            if ch.isdigit():
                f += int(ch)
            else:
                sq = "abcdefgh"[f] + str(rank)
                if i + 1 < len(row) and row[i + 1] == "~":
                    out[sq] = ch + "~"
                    i += 1
                else:
                    out[sq] = ch
                f += 1
            i += 1
    return out


def captured_piece(fen: str, move: str) -> str | None:
    """Letter of the piece captured by `move` (case = its colour), pawn if promoted."""
    if "@" in move:
        return None
    frm, to = move[:2], move[2:4]
    bm = _board_map(fen)
    target = bm.get(to)
    if target is None:
        mover = bm.get(frm, "")
        if mover[:1].lower() == "p" and frm[0] != to[0]:   # en passant
            return "p" if mover[0].isupper() else "P"
        return None
    if target.endswith("~"):
        return "P" if target[0].isupper() else "p"
    return target


def holdings(fen: str) -> str:
    return fen[fen.index("[") + 1: fen.index("]")]


def add_to_hand(fen: str, piece: str) -> str:
    i = fen.index("]")
    return fen[:i] + piece + fen[i:]


def side_to_move(fen: str) -> str:
    return fen.split("]")[1].split()[0]


def legal_moves(fen: str) -> list[str]:
    return sf.legal_moves(VARIANT, fen, [])


def play(fen: str, move: str) -> str:
    return sf.get_fen(VARIANT, fen, [move])


def is_mated(fen_before: str, move: str) -> bool:
    """`move` was just played from `fen_before`: did it give mate?

    pyffish has no in-check query, so we ask whether the move gave check.
    No legal move without check is not a loss in bughouse: that player waits for a piece.
    """
    if legal_moves(play(fen_before, move)):
        return False
    return sf.gives_check(VARIANT, fen_before, [move])


def king_exposure(fen: str, color: str) -> int:
    """Empty squares next to the king of this color: where drops can land on it."""
    rows = fen.split("[")[0].split()[0].split("/")
    grid = set()
    king = None
    for r, row in enumerate(rows):
        c = 0
        for ch in row:
            if ch.isdigit():
                c += int(ch)
            elif ch == "~":
                continue
            else:
                grid.add((7 - r, c))
                if ch == ("K" if color == "w" else "k"):
                    king = (7 - r, c)
                c += 1
    if king is None:
        return 0
    r, c = king
    return sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
               if (dr or dc) and 0 <= r + dr < 8 and 0 <= c + dc < 8 and (r + dr, c + dc) not in grid)
