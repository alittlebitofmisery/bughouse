"""Turn chess.com bughouse game records into value-net training rows.

chess.com's public API (api.chess.com/pub/player/<user>/games/YYYY/MM) gives
one board per bughouse game, with moves in its compact "tcn" code and no clock
times. The partner board is not included, so the hand is only partly known:
a piece shows up in the hand just before it is dropped. Hands in these rows
are therefore a lower bound on what the player really held.

Each row: fen, result for the side to move's team (1 win, 0 loss, 0.5 draw),
and plies_left (plies to the end of this board's game), so training can start
from the endgame.

Usage:
  python3 train/chesscom_import.py ARCHIVE_JSON... --out data_cc
(one jsonl file per game, the same layout as BH_LOG_DIR self-play data)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board  # noqa: E402

TCN = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?{~}(^)[_]@#$,./&-*++="
PIECES = "qnrbkp"


def _sq(i: int) -> str:
    return "abcdefgh"[i % 8] + str(i // 8 + 1)


def decode_tcn(t: str) -> list[str]:
    """chess.com tcn -> UCI-style moves; drops come out as 'N@f3'."""
    out = []
    for i in range(0, len(t) - 1, 2):
        b, c = TCN.index(t[i]), TCN.index(t[i + 1])
        promo = ""
        if c > 63:
            promo = PIECES[(c - 64) // 3]
            c = b + (-8 if b < 16 else 8) + ((c - 1) % 3) - 1
        if b > 75:
            out.append(PIECES[b - 79].upper() + "@" + _sq(c))
        else:
            out.append(_sq(b) + _sq(c) + promo)
    return out


WIN_WORDS = {"win", "bughousepartnerwin"}
DRAW_WORDS = {"repetition", "stalemate", "agreed", "insufficient", "50move", "timevsinsufficient"}


def white_score(g: dict) -> float | None:
    w = g["white"]["result"]
    b = g["black"]["result"]
    if w in WIN_WORDS:
        return 1.0
    if b in WIN_WORDS:
        return 0.0
    if w in DRAW_WORDS:
        return 0.5
    return None


def game_rows(g: dict) -> list[dict] | None:
    ws = white_score(g)
    if ws is None or g.get("initial_setup", board.START.split("[")[0]) .split()[0] != board.START.split("[")[0]:
        return None
    moves = decode_tcn(g["tcn"])
    fen = board.START
    fens = []
    for m in moves:
        if "@" in m:
            piece = m[0] if board.side_to_move(fen) == "w" else m[0].lower()
            if piece not in board.holdings(fen):
                fen = board.add_to_hand(fen, piece)      # arrived from the partner board
        if m not in board.legal_moves(fen):
            return None                                   # decode or rules mismatch: skip game
        fens.append(fen)
        fen = board.play(fen, m)
    n = len(fens)
    rows = []
    for i, f in enumerate(fens):
        stm_white = board.side_to_move(f) == "w"
        rows.append({"fen": f, "cp": None, "mate": None,
                     "result": ws if stm_white else 1 - ws, "plies_left": n - i})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-rating", type=int, default=1000, help="skip games where either player is rated below this")
    a = ap.parse_args()
    seen, kept, skipped, nrows = set(), 0, 0, 0
    os.makedirs(a.out, exist_ok=True)
    if True:
        for p in a.archives:
            for g in json.load(open(p)).get("games", []):
                if g.get("rules") != "bughouse" or g["uuid"] in seen:
                    continue
                seen.add(g["uuid"])
                if min(g["white"].get("rating", 0), g["black"].get("rating", 0)) < a.min_rating:
                    skipped += 1
                    continue
                rows = game_rows(g)
                if rows is None:
                    skipped += 1
                    continue
                kept += 1
                nrows += len(rows)
                with open(os.path.join(a.out, f"cc_{g['uuid']}.jsonl"), "w") as out:
                    out.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"kept {kept} games ({nrows} positions), skipped {skipped}")


if __name__ == "__main__":
    main()
