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
    # v2 ("anchored") settings: play the engine's own single-PV move unless a
    # candidate's partner-board gain clearly outweighs what it costs here.
    version: int = 1
    anchor_nodes: int = 100_000    # single-PV search, same as a plain engine
    judge: str = "search"          # "search", "material", "net" or "net2" (two-board net)
    net_path: str = "models/value.npz"  # net judge: trained value network
    partner_nodes: int = 200_000   # search judge: size of each partner-board search
    piece_wp: float = 0.04         # material judge: win chance per pawn-unit in hand
    settle_plies: int = 6          # follow a line until trades settle, up to this many plies
    hand_values: dict | None = None  # material judge: piece -> pawn units (default HAND_VALUE)
    # Trade rule: trade on the board that is doing worse, avoid trades on the
    # board that is doing better, and on black trade early in the opening.
    trade_k: float = 0.0           # win chance per traded pawn-unit per unit of board gap (0 = off)
    trade_black: float = 0.3       # extra pull towards trades for black in the opening
    trade_opening_moves: int = 15  # "opening" = up to this move number
    trade_eval_nodes: int = 30_000
    # Node budget of the opponent's plain engine. All searches above are sized
    # for 100k; with budget set they scale by budget / 100k, so the anchor
    # always searches as deep as the engine it plays against.
    budget: int | None = None
    # Material judge: a piece in hand is worth more against an exposed king.
    # Value = hand value + k * (empty squares next to the target king - 2).
    # Real games show this mostly for the queen (see README).
    exposure_k: dict | None = None
    # Partner signals: when the partner sits waiting for a piece type, a line
    # that wins that piece here gets this much extra team value.
    need_bonus: float = 0.0
    trade_request_bonus: float = 0.0   # partner signalled "TRADE": value of sending them anything
    # Sharp positions (pieces in my hand and the enemy king has at least
    # sharp_exposure empty squares around it, or either king is in check):
    # search the anchor move sharp_mult times deeper to find drop mates.
    sharp_mult: float = 1.0
    # material judge: scale piece gains by how open the partner's game is, from a two-board net
    ctx_net: str | None = None
    ctx_scale: float = 1.0
    # "One mind": anticipate the pieces the teammate's expected line on the other
    # board will send here, and prefer moves that are good once they arrive.
    anticipate: float = 0.0          # weight of the with-pieces score (0 = off)
    anticipate_nodes: int = 30000
    sharp_exposure: int = 3

    def __post_init__(self):
        if self.budget:
            f = self.budget / 100_000
            for k in ("cand_nodes", "leaf_nodes", "anchor_nodes", "partner_nodes", "trade_eval_nodes"):
                setattr(self, k, int(getattr(self, k) * f))


# Commonly used bughouse values for a piece in hand, in pawn units.
HAND_VALUE = {"P": 1.0, "N": 2.0, "B": 2.0, "R": 2.0, "Q": 4.0}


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

    def _anchor(self, fen: str) -> SearchResult:
        key = f"a|{fen}"
        if key not in self._cache:
            nodes = self.cfg.anchor_nodes
            if self.cfg.sharp_mult != 1.0 and self._sharp(fen):
                nodes = int(nodes * self.cfg.sharp_mult)
                self.sharp_count = getattr(self, "sharp_count", 0) + 1
            self._cache[key] = self.engine.search(fen, nodes=nodes)
        return self._cache[key]

    def _sharp(self, fen: str) -> bool:
        me = board.side_to_move(fen)
        hand = board.holdings(fen)
        mine = [c for c in hand if (c.isupper() if me == "w" else c.islower())]
        enemy = "b" if me == "w" else "w"
        if mine and board.king_exposure(fen, enemy) >= self.cfg.sharp_exposure:
            return True
        return self._in_check(fen)

    @staticmethod
    def _in_check(fen: str) -> bool:
        try:
            import pyffish as sf
            return bool(sf.gives_check(board.VARIANT, fen, []))
        except Exception:
            return False

    def _net_wp(self, fen: str, color: str) -> float:
        if not hasattr(self, "_net"):
            from .valuenet import ValueNet
            self._net = ValueNet.load(self.cfg.net_path)
        key = f"n|{fen}"
        if key not in self._cache:
            self._cache[key] = self._net.predict(fen)
        wp = self._cache[key]
        return wp if board.side_to_move(fen) == color else 1 - wp

    def _net2_wp(self, fen: str, other_fen: str, color: str) -> float:
        """Two-board net: win chance for `color`'s team from board `fen`, with `other_fen` beside it."""
        if not hasattr(self, "_net"):
            from .valuenet import ValueNet
            self._net = ValueNet.load(self.cfg.net_path)
        key = f"n2|{fen}|{other_fen}"
        if key not in self._cache:
            self._cache[key] = self._net.predict2(fen, other_fen)
        wp = self._cache[key]
        return wp if board.side_to_move(fen) == color else 1 - wp

    def _partner_wp(self, fen: str, color: str) -> float:
        key = f"p|{fen}"
        if key not in self._cache:
            self._cache[key] = self.engine.search(fen, nodes=self.cfg.partner_nodes)
        r: SearchResult = self._cache[key]
        wp = win_prob(r)
        return wp if board.side_to_move(fen) == color else 1 - wp

    def _settled_flows(self, fen: str, line: list[str]) -> tuple[list[str], list[str]]:
        """Pieces each side captures along a line, followed until the trades stop."""
        mine, theirs, f = [], [], fen
        for i, mv in enumerate(line[: self.cfg.settle_plies]):
            try:
                cap = board.captured_piece(f, mv)
                f = board.play(f, mv)
            except Exception:
                break
            if cap:
                (mine if i % 2 == 0 else theirs).append(cap)
            elif i >= 1:
                break
        return mine, theirs

    def partner_gain(self, partner_fen: str, partner_color: str, to_partner: list[str],
                     to_their_side: list[str], my_fen: str | None = None) -> float:
        """Change in the partner's win chance from these pieces arriving on their board."""
        if not to_partner and not to_their_side:
            return 0.0
        if self.cfg.judge == "net2" and my_fen is not None:
            g = partner_fen
            for c in to_partner + to_their_side:
                g = board.add_to_hand(g, c)
            return (self._net2_wp(g, my_fen, partner_color)
                    - self._net2_wp(partner_fen, my_fen, partner_color))
        if self.cfg.judge == "net":
            g = partner_fen
            for c in to_partner + to_their_side:
                g = board.add_to_hand(g, c)
            return self._net_wp(g, partner_color) - self._net_wp(partner_fen, partner_color)
        if self.cfg.judge == "material":
            hv = self.cfg.hand_values or HAND_VALUE
            ek = self.cfg.exposure_k or {}
            enemy = "b" if partner_color == "w" else "w"
            def val(c, target_color):
                v = hv[c.upper()]
                k = ek.get(c.upper())
                if k:
                    v = max(v / 2, v + k * (board.king_exposure(partner_fen, target_color) - 2))
                return v
            units = sum(val(c, enemy) for c in to_partner) - sum(val(c, partner_color) for c in to_their_side)
            gain = self.cfg.piece_wp * units
            if self.cfg.ctx_net and my_fen is not None:
                # Pieces matter most when the partner's game is still open: scale by
                # 4p(1-p), p = the two-board net's win chance for the partner.
                if not hasattr(self, "_net"):
                    from .valuenet import ValueNet
                    self._net = ValueNet.load(self.cfg.ctx_net)
                p = self._net2_wp(partner_fen, my_fen, partner_color)
                gain *= self.cfg.ctx_scale * 4 * p * (1 - p)
            return gain
        g = partner_fen
        for c in to_partner + to_their_side:
            g = board.add_to_hand(g, c)
        # Same search size on both sides of the difference, so its bias cancels.
        return self._partner_wp(g, partner_color) - self._partner_wp(partner_fen, partner_color)

    def decide_v2(self, fen: str, partner_fen: str, partner_need: str | None = None) -> tuple[str | None, str]:
        cfg = self.cfg
        me = board.side_to_move(fen)
        partner_color = "b" if me == "w" else "w"
        anchor = self._anchor(fen)
        mine = self._cands(fen, cfg.my_candidates)
        if not mine or anchor.bestmove is None:
            return anchor.bestmove or (mine[0][0][0] if mine else None), "anchor"
        top_wp = win_prob(mine[0][1])
        trade_sign = 0.0
        if cfg.trade_k:
            # Positive: trading on my board helps the team (my partner is doing better than me).
            key = f"t|{partner_fen}"
            if key not in self._cache:
                self._cache[key] = self.engine.search(partner_fen, nodes=cfg.trade_eval_nodes)
            pr = self._cache[key]
            p_wp = win_prob(pr) if board.side_to_move(partner_fen) == partner_color else 1 - win_prob(pr)
            trade_sign = p_wp - win_prob(anchor)
            move_no = int(fen.split()[-1]) if fen.split()[-1].isdigit() else 99
            if me == "b" and move_no <= cfg.trade_opening_moves:
                trade_sign += cfg.trade_black
        incoming = self._incoming(partner_fen) if cfg.anticipate else []
        if incoming:
            return self._decide_anticipating(fen, partner_fen, partner_color, anchor, mine, incoming, partner_need)
        scored = []
        for line, r in mine:
            if r.mate is not None and r.mate < 0:
                continue                      # never walk into a mate here
            loss = top_wp - win_prob(r)
            to_p, to_them = self._settled_flows(fen, line)
            gain = self.partner_gain(partner_fen, partner_color, to_p, to_them, my_fen=fen)
            if partner_need and cfg.need_bonus and partner_need in [c.upper() for c in to_p]:
                gain += cfg.need_bonus
            if partner_need == "TRADE" and cfg.trade_request_bonus and to_p:
                gain += cfg.trade_request_bonus     # partner asked for any pieces (after a sacrifice)
            bonus = 0.0
            if cfg.trade_k and to_p and to_them:
                traded = min(sum(HAND_VALUE[c.upper()] for c in to_p), sum(HAND_VALUE[c.upper()] for c in to_them))
                bonus = cfg.trade_k * traded * trade_sign
            scored.append((cfg.partner_weight * gain - loss + bonus, line[0], loss, gain + bonus))
        if not scored:
            return anchor.bestmove, "anchor"
        # The anchor is the engine's own choice and costs nothing by definition;
        # MultiPV and single-PV scores disagree a little, and that noise must
        # not be enough to switch moves on its own.
        best = max(scored)
        if best[1] != anchor.bestmove and best[3] > 0 and best[0] > cfg.margin:
            return best[1], (f"team move {best[1]} over {anchor.bestmove}: costs {best[2]:.2f} here, "
                             f"partner {best[3]:+.2f}")
        return anchor.bestmove, "anchor"

    def _incoming(self, partner_fen: str) -> list[str]:
        """Pieces the expected line on the other board will capture (case = colour)."""
        try:
            cands = self._cands(partner_fen, 1)
        except Exception:
            return []
        if not cands:
            return []
        a, b = self._settled_flows(partner_fen, cands[0][0])
        return a + b

    def _wp_with(self, fen: str, move: str, pieces: list[str], me: str) -> float:
        """My win chance after `move`, with `pieces` added to the hands."""
        key = f"w|{fen}|{move}|{''.join(sorted(pieces))}"
        if key not in self._cache:
            try:
                f = board.play(fen, move)
                for c in pieces:
                    f = board.add_to_hand(f, c)
                r = self.engine.search(f, nodes=self.cfg.anticipate_nodes)
                wp = win_prob(r)
                self._cache[key] = wp if board.side_to_move(f) == me else 1 - wp
            except Exception:
                self._cache[key] = None
        return self._cache[key]

    def _decide_anticipating(self, fen, partner_fen, partner_color, anchor, mine, incoming, partner_need):
        cfg, me = self.cfg, board.side_to_move(fen)
        a = cfg.anticipate
        rows = []
        for line, r in mine:
            if r.mate is not None and r.mate < 0:
                continue
            w = self._wp_with(fen, line[0], incoming, me)
            v = win_prob(r) if w is None else (1 - a) * win_prob(r) + a * w
            to_p, to_them = self._settled_flows(fen, line)
            gain = self.partner_gain(partner_fen, partner_color, to_p, to_them, my_fen=fen)
            if partner_need and cfg.need_bonus and partner_need in [c.upper() for c in to_p]:
                gain += cfg.need_bonus
            rows.append((v + cfg.partner_weight * gain, line[0], v, gain))
        if not rows:
            return anchor.bestmove, "anchor"
        anchor_row = next((x for x in rows if x[1] == anchor.bestmove), None)
        best = max(rows)
        if anchor_row is None or best[1] == anchor.bestmove or best[0] - anchor_row[0] <= cfg.margin:
            return anchor.bestmove, "anchor"
        self.anticipated = getattr(self, "anticipated", 0) + 1
        return best[1], (f"one-mind move {best[1]} over {anchor.bestmove}, expecting {''.join(incoming)}: "
                         f"{best[2]:.2f} vs {anchor_row[2]:.2f} here, partner {best[3]:+.2f}")

    def decide(self, fen: str, partner_fen: str, partner_need: str | None = None) -> tuple[str | None, str]:
        if len(self._cache) > 5000:
            self._cache.clear()
        if self.cfg.version == 2:
            return self.decide_v2(fen, partner_fen, partner_need)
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
