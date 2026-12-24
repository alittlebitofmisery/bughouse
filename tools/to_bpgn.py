"""Turn the bot's recorded games into BPGN, the usual text format for bughouse games.

The result can be pasted into the game viewer (viewer/index.html) or any other
BPGN reader. Reads either kind of recording:

  * round_NNNN.npy (or .npy.gz) from train/selfplay_loop.py: one row per decision
  * game_*.jsonl from sim/match.py with BH_LOG_DIR: one line per move, one game per file

  python3 tools/to_bpgn.py round_0001.npy --list
  python3 tools/to_bpgn.py round_0001.npy --game 1391
  python3 tools/to_bpgn.py round_0001.npy --first 100 --out games.bpgn

In BPGN, board A's moves are numbered 1A. (White) and 1a. (Black), board B's 1B.
and 1b., in the order they were played, each followed by the seconds left on the
mover's clock. WhiteA and BlackB are one team; Result is from their side.
Self-play starts each clock at a different time, which plain BPGN cannot say, so
those games carry an extra tag: [Clocks "whiteA blackA whiteB blackB"].
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np
import pyffish as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bughouse_bot import board  # noqa: E402

PIECES = "PNBRQKpnbrqk"
HAND = "PNBRQ"
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
SEAT = {(0, "w"): "WhiteA", (0, "b"): "BlackA", (1, "w"): "WhiteB", (1, "b"): "BlackB"}


def name(s: int) -> str:
    return "abcdefgh"[s % 8] + str(s // 8 + 1)


def index_to_uci(x: int) -> str:
    """Undo onemind.move_index. Promotions come back without their piece."""
    plane, s = divmod(int(x), 64)
    if plane >= 64:
        return HAND[plane - 64] + "@" + name(s)
    df, dr = KNIGHT[plane - 56] if plane >= 56 else (d * (plane % 7 + 1) for d in DIRS[plane // 7])
    return name(s) + name(s + df + 8 * dr)


def row_fen(r, k: int) -> str:
    rows = []
    for rank in range(7, -1, -1):
        out, gap = "", 0
        for p in r["sq"][k][rank * 8: rank * 8 + 8]:
            if p:
                out += (str(gap) if gap else "") + PIECES[p - 1]
                gap = 0
            else:
                gap += 1
        rows.append(out + (str(gap) if gap else ""))
    hand = "".join(c * int(n) for c, n in zip(HAND + HAND.lower(), r["hand"][k]))
    castle = "".join(c for c, on in zip("KQkq", r["castle"][k]) if on) or "-"
    return f"{'/'.join(rows)}[{hand}] {'w' if r['white'][k] else 'b'} {castle} - 0 1"


def placement(fen: str) -> str:
    return fen.split("[")[0].replace("~", "")


def leads_to(fen: str, after: str) -> list[str]:
    """Legal moves that turn `fen` into the placement `after`."""
    a, b = board._board_map(fen.replace("~", "")), board._board_map(after)
    changed = {s for s in a.keys() | b.keys() if a.get(s) != b.get(s)}
    near = [m for m in board.legal_moves(fen) if m[2:4] in changed and ("@" in m) == (len(changed) == 1)]
    return [m for m in near if placement(board.play(fen, m)) == after]


class Record:
    """Plays the moves over and collects the text."""

    def __init__(self, fens, clocks):
        self.start, self.first = list(fens), [list(c) for c in clocks]
        self.fens, self.clock, self.since = list(fens), [list(c) for c in clocks], [0.0, 0.0]
        self.ply = [0 if board.side_to_move(f) == "w" else 1 for f in fens]
        self.text = []

    def flag(self, b: int) -> float:
        return self.since[b] + self.clock[b][self.ply[b] % 2]

    def move(self, b: int, mv: str, t: float) -> bool:
        """Plays `mv` at time t (ms). True if it is mate."""
        side = self.ply[b] % 2
        self.clock[b][side] -= t - self.since[b]
        self.since[b] = t
        san = sf.get_san(board.VARIANT, self.fens[b], mv)
        mate = board.is_mated(self.fens[b], mv)
        if mate:
            san = san.rstrip("+#") + "#"
        cap = board.captured_piece(self.fens[b], mv)
        self.fens[b] = board.play(self.fens[b], mv)
        if cap:
            self.fens[1 - b] = board.add_to_hand(self.fens[1 - b], cap)
        letter = "AB"[b] if side == 0 else "ab"[b]
        self.text.append(f"{self.ply[b] // 2 + 1}{letter}. {san} {{{self.clock[b][side] / 1000:.1f}}}")
        self.ply[b] += 1
        return mate

    def bpgn(self, event: str, team0: float | None, why: str) -> str:
        result = {1.0: "1-0", 0.0: "0-1", 0.5: "1/2-1/2"}.get(team0, "*")
        flat = [c / 1000 for pair in self.first for c in pair]
        tags = [("Event", event), ("Site", "Bughouse bot self-play"), ("WhiteA", "Bot"), ("BlackA", "Bot"),
                ("WhiteB", "Bot"), ("BlackB", "Bot"), ("TimeControl", f"{max(flat):.0f}+0"), ("Result", result)]
        if len(set(flat)) > 1:
            tags.append(("Clocks", " ".join(f"{c:.1f}" for c in flat)))
        if any(f.split()[0] != board.START.split()[0] for f in self.start):
            tags += [("SetUp", "1"), ("FEN", " | ".join(self.start))]
        lines = [f'[{k} "{v}"]' for k, v in tags] + [""]
        for i in range(0, len(self.text), 4):
            lines.append(" ".join(self.text[i:i + 4]))
        return "\n".join(lines) + f"\n{{{why}}} {result}\n"


def from_rows(rows, event: str) -> str:
    """One self-play game: every decision, and the time the player took over it."""
    rec = Record([row_fen(rows[0], k) for k in (0, 1)], rows[0]["clock"].astype(float))
    full = [rows[0]["clock"][k].astype(float).sum() for k in (0, 1)]
    plan = []                                            # (time the move lands, board, row number)
    for i, r in enumerate(rows):
        if r["played"] >= 0:
            b = int(r["mover"])
            plan.append((full[b] - r["clock"][b].astype(float).sum() + float(r["spent"]), b, i))
    why, team0 = "Game stopped at the move limit", 0.5
    plan.sort()
    for i in range(len(plan) - 1):                       # same moment, give or take rounding: board A first, as in the engine
        if plan[i + 1][0] - plan[i][0] < 0.1 and plan[i + 1][1] < plan[i][1]:
            plan[i], plan[i + 1] = plan[i + 1], plan[i]
    for t, b, i in plan:
        late = min((0, 1), key=rec.flag)
        if rec.flag(late) < t - 0.5:
            break
        fen = rec.fens[b]
        mv = index_to_uci(rows[i]["played"])
        options = [m for m in board.legal_moves(fen) if m[:4] == mv]
        after = next((placement(row_fen(r, b)) for r in rows[i + 1:] if r["white"][b] != rows[i]["white"][b]), None)
        options = [m for m in options if placement(board.play(fen, m)) == after] or sorted(options, key=lambda m: m[4:] != "q")
        if not options:
            raise ValueError(f"{mv} is not legal in {fen}")
        if rec.move(b, options[0], t):
            loser = board.side_to_move(rec.fens[b])
            why, team0 = f"{SEAT[b, loser]} checkmated", float((b == 0) == (loser == "b"))
            break
    else:
        late = min((0, 1), key=rec.flag)
    if "checkmated" not in why and float(rows[0]["result"]) != 0.5:
        loser = board.side_to_move(rec.fens[late])
        why, team0 = f"{SEAT[late, loser]} forfeits on time", float((late == 0) == (loser == "b"))
    if team0 != float(rows[0]["result"]):
        raise ValueError(f"replay ends with {team0} ({why}), the recording says {rows[0]['result']}")
    return rec.bpgn(event, team0, why)


def from_lines(lines: list[dict], event: str, minutes: float) -> str:
    """One sim/match.py game: the position before every move and when the move was made."""
    first = lines[0]
    b = 0 if (board.side_to_move(first["fen"]) == "w") == (first["team"] == 0) else 1
    fens = [first["fen"], first["pfen"]] if b == 0 else [first["pfen"], first["fen"]]
    rec = Record(fens, [[minutes * 60_000.0] * 2] * 2)
    team0 = first["result"] if first["team"] == 0 else 1 - first["result"]
    why = "The recording does not hold the last move"
    boards = [0 if (board.side_to_move(x["fen"]) == "w") == (x["team"] == 0) else 1 for x in lines]
    for i, x in enumerate(lines):
        b, fen = boards[i], rec.fens[boards[i]]
        if i + 1 < len(lines):
            n = lines[i + 1]
            after = placement(n["fen"] if boards[i + 1] == b else n["pfen"])
            fits = leads_to(fen, after)
            if not fits:
                raise ValueError(f"no move leads from {fen} to {after}")
        else:
            won = x["result"] == 1.0
            fits = [m for m in board.legal_moves(fen) if board.is_mated(fen, m)] if won else []
            if len(fits) != 1:
                break
        if rec.move(b, fits[0], x["t"]):
            why = f"{SEAT[b, board.side_to_move(rec.fens[b])]} checkmated"
    return rec.bpgn(event, team0, why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--game", type=int, nargs="*", help="only these game ids (.npy)")
    ap.add_argument("--first", type=int, help="at most this many games")
    ap.add_argument("--list", action="store_true", help="show the game ids and their number of decisions, write nothing")
    ap.add_argument("--minutes", type=float, default=1.0, help="starting clock of .jsonl games")
    ap.add_argument("--out", help="file to write; default: print")
    a = ap.parse_args()
    games = []
    for path in a.files:
        stem = os.path.basename(path).split(".")[0]
        if path.endswith(".jsonl"):
            games.append((path, lambda p=path, s=stem: from_lines([json.loads(x) for x in open(p)], s, a.minutes)))
            continue
        with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
            rows = np.load(f)
        ids, count = np.unique(rows["game"], return_counts=True)
        if a.list:
            print("\n".join(f"{i}\t{n}" for i, n in zip(ids, count)))
        for i in ids:
            if not a.game or i in a.game:
                games.append((f"{path} game {i}", lambda i=i, r=rows, s=stem: from_rows(r[r["game"] == i], f"Bot self-play, {s} game {i}")))
    if a.list:
        return
    done = []
    for label, make in games[:a.first]:
        try:
            done.append(make())
        except ValueError as e:
            print(f"skipped {label}: {e}", file=sys.stderr)
    text = "\n".join(done)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        print(f"{len(done)} games written to {a.out}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
