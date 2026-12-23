"""Encoding for the one-mind net: one network that sees both of a team's boards.

A position is a pair of boards. It is always shown from one team's side: board
"A" is the one where that team plays White, board "B" the one where it plays
Black, turned round so the team's pieces move up the board on both.

Moves are numbered plane * 64 + square, squares counted a1 = 0 ... h8 = 63:
  planes 0-55   queen-like moves, 8 directions x 7 distances, from-square
  planes 56-63  knight moves, from-square
  planes 64-68  drops P N B R Q, to-square
Promotions other than to a queen share the queen's number.
"""
from __future__ import annotations

import numpy as np

PIECES = "PNBRQK"
HAND = "PNBRQ"
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]     # (file, rank)
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
N_PLANES = 69
N_MOVES = N_PLANES * 64
START_CLOCK_MS = 60_000.0


def _sq(s: str) -> int:
    return (ord(s[0]) - 97) + 8 * (int(s[1]) - 1)


def move_index(mv: str) -> int:
    """Number of a UCI move, with the board seen from White's side."""
    if "@" in mv:
        return (64 + HAND.index(mv[0].upper())) * 64 + _sq(mv[2:4])
    a, b = _sq(mv[:2]), _sq(mv[2:4])
    df, dr = b % 8 - a % 8, b // 8 - a // 8
    if (df, dr) in KNIGHT:
        return (56 + KNIGHT.index((df, dr))) * 64 + a
    dist = max(abs(df), abs(dr))
    return (DIRS.index((df // dist, dr // dist)) * 7 + dist - 1) * 64 + a


def _flip_table() -> np.ndarray:
    t = np.zeros(N_MOVES, np.int64)
    for p in range(N_PLANES):
        if p < 56:
            q = DIRS.index((DIRS[p // 7][0], -DIRS[p // 7][1])) * 7 + p % 7
        elif p < 64:
            q = 56 + KNIGHT.index((KNIGHT[p - 56][0], -KNIGHT[p - 56][1]))
        else:
            q = p
        for s in range(64):
            t[p * 64 + s] = q * 64 + (s ^ 56)
    return t


FLIP = _flip_table()      # same move with the board turned round (ranks swapped)


def parse_fen(fen: str):
    """(squares[64] with 0 empty, 1-6 white PNBRQK, 7-12 black; hands[10] white then black;
    castling[4] KQkq; 1 if White is to move). White's view."""
    sq = np.zeros(64, np.int8)
    for r, row in enumerate(fen.split("[")[0].split()[0].split("/")):
        f = 0
        for ch in row:
            if ch == "~":
                continue
            if ch.isdigit():
                f += int(ch)
                continue
            sq[(7 - r) * 8 + f] = PIECES.index(ch.upper()) + (1 if ch.isupper() else 7)
            f += 1
    hand = np.zeros(10, np.int8)
    for ch in fen[fen.index("[") + 1: fen.index("]")]:
        if ch.upper() in HAND:
            hand[HAND.index(ch.upper()) + (0 if ch.isupper() else 5)] += 1
    rest = fen.split("]")[1].split()
    return sq, hand, np.array([c in rest[1] for c in "KQkq"], np.int8), int(rest[0] == "w")


_SWAP = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], np.int8)


def flip_side(sq, hand, castle, clock):
    """Turn boards round: Black's pieces become the team's own. Arrays may be batched."""
    s = _SWAP[sq].reshape(sq.shape[:-1] + (8, 8))[..., ::-1, :].reshape(sq.shape)
    return (s, np.concatenate([hand[..., 5:], hand[..., :5]], -1),
            np.concatenate([castle[..., 2:], castle[..., :2]], -1), clock[..., ::-1])


def team_view(fens, clocks, team: int):
    """Net inputs for one position from `team`'s side.

    fens: the two boards; clocks: ms left as [[white0, black0], [white1, black1]].
    Team 0 is White on board 0 and Black on board 1; team 1 the reverse.
    Returns arrays stacked as (A, B): squares, hands, castling, clocks, team-to-move.
    """
    out = []
    for b in ((0, 1) if team == 0 else (1, 0)):
        sq, hand, castle, white = parse_fen(fens[b])
        clock = np.array(clocks[b], np.float32)
        if len(out) == 1:          # the team is Black here
            sq, hand, castle, clock = flip_side(sq, hand, castle, clock)
            white = 1 - white
        out.append((sq, hand, castle, clock, white))
    return tuple(np.stack([np.asarray(o[i]) for o in out]) for i in range(5))
