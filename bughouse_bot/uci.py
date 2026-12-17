"""Thin UCI driver for Fairy-Stockfish running the `bughouse` variant.

Fairy-Stockfish searches one board. Everything that is specific to having two
boards and four clocks lives above this layer (see planner.py).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    bestmove: str | None
    cp: int | None = None          # centipawns from side to move, if not a mate score
    mate: int | None = None        # moves to mate (+ we mate, - we get mated)
    depth: int = 0
    nodes: int = 0
    nodes_by_depth: dict[int, int] = field(default_factory=dict)

    def score(self) -> int:
        """Single number for comparisons: mate scores pushed to +/-100000."""
        if self.mate is not None:
            return 100000 - abs(self.mate) if self.mate > 0 else -100000 + abs(self.mate)
        return self.cp or 0


class Engine:
    def __init__(self, path: str, hash_mb: int = 16, threads: int = 1, evalfile: str | None = None):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self._send("uci")
        self._wait("uciok")
        self._send("setoption name UCI_Variant value bughouse")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send(f"setoption name Threads value {threads}")
        if evalfile == "classical":
            self._send("setoption name Use NNUE value false")
        elif evalfile:
            # Fairy-Stockfish only loads a net whose file name starts with the variant
            # name, so a crazyhouse net must be saved as bughouse-*.nnue.
            self._send(f"setoption name EvalFile value {evalfile}")
        self._send("isready")
        self._wait("readyok")

    def _send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _wait(self, token: str) -> None:
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith(token):
                return

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._wait("readyok")

    def search(self, fen: str, depth: int | None = None, nodes: int | None = None) -> SearchResult:
        self._send(f"position fen {fen}")
        cmd = "go"
        if depth:
            cmd += f" depth {depth}"
        if nodes:
            cmd += f" nodes {max(1, int(nodes))}"
        self._send(cmd)
        res = SearchResult(bestmove=None)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "bestmove":
                mv = parts[1] if len(parts) > 1 else None
                res.bestmove = None if mv in (None, "(none)", "0000") else mv
                return res
            if parts[0] == "info" and "depth" in parts and "score" in parts and "nodes" in parts:
                if "lowerbound" in parts or "upperbound" in parts:
                    continue
                d = int(parts[parts.index("depth") + 1])
                n = int(parts[parts.index("nodes") + 1])
                kind = parts[parts.index("score") + 1]
                val = int(parts[parts.index("score") + 2])
                res.depth, res.nodes = d, n
                res.nodes_by_depth[d] = n
                if kind == "cp":
                    res.cp, res.mate = val, None
                else:
                    res.mate, res.cp = val, None

    def search_multipv(self, fen: str, k: int, nodes: int) -> list[tuple[str, SearchResult]]:
        """Top-k root moves with their scores and principal variations."""
        self._send(f"setoption name MultiPV value {k}")
        self._send(f"position fen {fen}")
        self._send(f"go nodes {max(1, int(nodes))}")
        lines: dict[int, tuple[int, SearchResult, list[str]]] = {}
        total = 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            parts = line.split()
            if parts and parts[0] == "bestmove":
                break
            if not parts or parts[0] != "info" or "pv" not in parts or "score" not in parts:
                continue
            if "lowerbound" in parts or "upperbound" in parts:
                continue
            idx = int(parts[parts.index("multipv") + 1]) if "multipv" in parts else 1
            d = int(parts[parts.index("depth") + 1])
            total = int(parts[parts.index("nodes") + 1])
            kind, val = parts[parts.index("score") + 1], int(parts[parts.index("score") + 2])
            r = SearchResult(bestmove=None, depth=d, nodes=total)
            if kind == "cp":
                r.cp = val
            else:
                r.mate = val
            pv = parts[parts.index("pv") + 1:]
            r.bestmove = pv[0]
            lines[idx] = (d, r, pv)
        self._send("setoption name MultiPV value 1")
        out = []
        for idx in sorted(lines):
            d, r, pv = lines[idx]
            r.nodes = total
            out.append((" ".join(pv), r))
        return out

    def close(self) -> None:
        try:
            self._send("quit")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()
