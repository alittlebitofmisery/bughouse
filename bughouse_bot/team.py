"""One brain for both seats of a team ("joint" mode).

With uniform clocks (every move costs the same time) the two boards move in
lockstep, so the next couple of moves on both boards can be planned together.
For the seat about to move, the brain looks at:

* my top candidate moves, each with the opponent's expected reply, and
* my partner's top candidate moves on the other board, each with their reply,

routes every captured piece to the hand it really reaches (in both
directions, so a piece my partner is about to win can already be counted in
my hand), scores both resulting boards, and picks the PAIR of moves that is
best for the team. My half of the pair is played; the partner re-plans on
its own turn with the same brain, so the plan stays consistent.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import board
from .planner import win_prob
from .uci import Engine, SearchResult


@dataclass
class BrainConfig:
    my_candidates: int = 5
    partner_candidates: int = 3
    cand_nodes: int = 100_000      # MultiPV search on each board
    leaf_nodes: int = 30_000       # score of each resulting board
    margin: float = 0.05           # leave my board-best move only for a clear team gain
    partner_weight: float = 1.0    # how much the partner board counts next to mine


def _flows(fen: str, line: list[str], plies: int = 2) -> tuple[str, list[str], list[str]]:
    """Play the first plies of a line; return the fen and the pieces each side captured."""
    mine, theirs = [], []
    f = fen
    for i, mv in enumerate(line[:plies]):
        try:
            cap = board.captured_piece(f, mv)
            f = board.play(f, mv)
        except Exception:
            break
        if cap:
            (mine if i % 2 == 0 else theirs).append(cap)
    return f, mine, theirs


def team_value(me: SearchResult, partner: SearchResult, partner_weight: float = 1.0) -> float:
    """Chance the team wins, from both boards' scores (each from its own seat's view).

    A forced mate on either board decides the match first, so the quicker
    forced result wins; otherwise the two boards count equally.
    """
    def forced(r):
        return None if r.mate is None else r.mate
    a, b = forced(me), forced(partner)
    if a is not None or b is not None:
        cands = [(abs(x), x > 0) for x in (a, b) if x is not None]
        return 1.0 if min(cands)[1] else 0.0  # noqa: E501
    return (win_prob(me) + partner_weight * win_prob(partner)) / (1 + partner_weight)


class TeamBrain:
    def __init__(self, engine: Engine, cfg: BrainConfig | None = None):
        self.engine = engine
        self.cfg = cfg or BrainConfig()
        self._cache: dict[str, object] = {}

    def _cands(self, fen: str, k: int) -> list[tuple[list[str], SearchResult]]:
        key = f"c{k}|{fen}"
        if key not in self._cache:
            out = self.engine.search_multipv(fen, k, self.cfg.cand_nodes)
            self._cache[key] = [(line.split(), r) for line, r in out]
        return self._cache[key]

    def _score(self, fen: str, seat_color: str) -> SearchResult:
        """Search a board and return the result from `seat_color`'s point of view."""
        key = f"s|{fen}"
        if key not in self._cache:
            self._cache[key] = self.engine.search(fen, nodes=self.cfg.leaf_nodes)
        r: SearchResult = self._cache[key]
        if board.side_to_move(fen) == seat_color:
            return r
        flipped = SearchResult(r.bestmove, depth=r.depth, nodes=r.nodes)
        flipped.cp = None if r.cp is None else -r.cp
        flipped.mate = None if r.mate is None else -r.mate
        return flipped

    def decide(self, fen: str, partner_fen: str) -> tuple[str | None, str]:
        if len(self._cache) > 5000:
            self._cache.clear()
        cfg = self.cfg
        me = board.side_to_move(fen)
        partner_color = "b" if me == "w" else "w"
        mine = self._cands(fen, cfg.my_candidates)
        if not mine:
            return None, "no move"
        if not board.legal_moves(partner_fen):
            partner_lines: list[list[str]] = [[]]
        elif board.side_to_move(partner_fen) == partner_color:
            partner_lines = [line for line, _ in self._cands(partner_fen, cfg.partner_candidates)]
        else:
            # Partner waits for their opponent: assume the expected reply, then partner's best.
            partner_lines = [self._cands(partner_fen, 1)[0][0][:2]]

        best = None
        board_best_value = None
        for line, my_r in mine:
            f1, my_caps, opp_caps = _flows(fen, line)
            for pline in partner_lines:
                plies = 2 if board.side_to_move(partner_fen) == partner_color else len(pline)
                g1, p_caps, popp_caps = _flows(partner_fen, pline, plies) if pline else (partner_fen, [], [])
                if board.side_to_move(partner_fen) != partner_color and pline:
                    p_caps, popp_caps = popp_caps, p_caps   # first ply there was the opponent's
                f2, g2 = f1, g1
                for c in p_caps:       # partner's captures land in my hand
                    f2 = board.add_to_hand(f2, c)
                for c in popp_caps:    # their opponent's captures land in my opponent's hand
                    f2 = board.add_to_hand(f2, c)
                for c in my_caps + opp_caps:
                    g2 = board.add_to_hand(g2, c)
                # My board: when nothing arrives from the partner board, the
                # MultiPV score from the full search is better than a smaller
                # re-search, which would let noise override the engine's choice.
                mine_r = my_r if f2 == f1 else self._score(f2, me)
                v = team_value(mine_r, self._score(g2, partner_color), cfg.partner_weight)
                if best is None or v > best[0]:
                    best = (v, line, pline)
                if line is mine[0][0] and (board_best_value is None or v > board_best_value):
                    board_best_value = v
        v, line, pline = best
        if line is not mine[0][0] and v > (board_best_value or 0) + cfg.margin:
            return line[0], (f"joint plan {line[0]} + partner {' '.join(pline[:2]) or '-'}: "
                             f"team {v:.2f} vs {board_best_value:.2f}")
        return mine[0][0][0], "board-best move is the team plan"
