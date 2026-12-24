"""Pre-search planner: decide how deep to think (or whether to sit) BEFORE searching.

Why decide first? In bughouse, thinking time is not free in the way it is in
normal chess:

* While I think, my clock runs and my opponent's does not. Every second I
  spend is a second of stalling ability I hand to my opponent, who can later
  sit on their move while my partner's board keeps going.
* While I think, the other board keeps playing. Pieces arrive in my hand, so a
  long search can end on a hand that no longer exists.
* Sometimes the best "move" is not to move at all (stalling): when I am about
  to be mated, or when I am one drop away from mate and waiting for the piece.

So the planner looks at all four clocks and a tiny probe search, then returns
one of three plans: MOVE_NOW (the probe already has the answer), SEARCH to a
fixed depth with a hard node cap, or SIT for a while.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import board
from .uci import Engine, SearchResult

PIECES_TO_TRY = "QRBNP"


def win_prob(r: SearchResult) -> float:
    """Expected score for the side to move, 0..1."""
    if r.mate is not None:
        return 1.0 if r.mate > 0 else 0.0
    return 1 / (1 + 10 ** (-(r.cp or 0) / 400))


@dataclass
class Clocks:
    """All times in milliseconds."""
    me: float
    opp: float
    partner: float
    partner_opp: float
    partner_sits: bool = False         # the partner is to move and sitting

    @property
    def lead(self) -> float:
        """How much longer I can sit than my opponent can."""
        return self.me - self.opp


@dataclass
class Plan:
    kind: str                 # "move", "search", "sit"
    depth: int = 0
    node_cap: int = 0
    move: str | None = None
    sit_ms: float = 0.0
    reason: str = ""
    probe_nodes: int = 0      # nodes already spent deciding (charged to the clock)
    need: str | None = None   # piece type (upper case) we are sitting for; told to the partner


@dataclass
class PlannerConfig:
    nps: float = 150_000          # nodes per second the clock is charged at
    probe_nodes: int = 2_000
    moves_to_go: float = 35.0
    lead_scale_ms: float = 20_000  # +-20 s of clock lead doubles / zeroes the budget
    min_factor: float = 0.35
    max_factor: float = 1.6
    sit_safety_ms: float = 1_500   # never sit below this clock lead (unless being mated)
    mated_sit_floor_ms: float = 2_000  # when being mated, sit until our clock is this low
    sit_quantum_ms: float = 1_000
    losing_cp: int = -600
    min_budget_ms: float = 50
    max_depth: int = 30
    allow_stall: bool = True       # sit when losing
    allow_wait: bool = True        # sit when one piece from mate
    use_volatility: bool = True    # shorten thinks when the other board is trading
    depth_first: bool = True       # choose a depth up front (False = node budget only)
    # Uniform mode: every move costs the same fixed clock time (e.g. 1 s), so
    # thinking is free and the only clock decision is whether to sit.
    uniform_move_ms: float | None = None
    think_nodes: int = 300_000     # search size per move in uniform mode
    team_eval: bool = False        # weigh what each candidate does to the partner board
    team_candidates: int = 4
    partner_nodes: int = 50_000
    partner_weight: float = 0.7
    team_margin: float = 0.08      # only leave the board-best move for a clear team gain
    use_signals: bool = False      # tell the partner what we need; hunt for what they need
    need_bonus: float = 0.25       # team-score bonus for a line that wins the partner's needed piece
    stall_needs_hope: float = 0.0  # stall when mated only if partner's win chance is above this
    # "Mate if I get piece X": tell the partner every move (not only while
    # sitting), and sit up to need_sit_ms for it even without a clock lead.
    broadcast_need: bool = False
    need_sit_ms: float = 0.0
    need_order: str = "QRBNP"
    need_probe_nodes: int = 0      # search size for the mate-with-X check (0 = probe_nodes)      # which piece to ask for first when several mate
    sit_when_partner_wins: float = 0.0  # sit (clock lead allowing) while partner's win chance is above this; 0 = off


@dataclass
class DepthModel:
    """Learns how many nodes each depth costs, from this engine's own searches."""
    nodes: dict[int, float] = field(default_factory=dict)
    branching: float = 2.2

    def update(self, nodes_by_depth: dict[int, int]) -> None:
        for d, n in nodes_by_depth.items():
            old = self.nodes.get(d)
            self.nodes[d] = n if old is None else 0.7 * old + 0.3 * n
        ds = sorted(self.nodes)
        if len(ds) >= 4:
            hi = ds[-1]
            lo = ds[-4]
            ratio = (self.nodes[hi] / max(1.0, self.nodes[lo])) ** (1 / (hi - lo))
            self.branching = min(4.0, max(1.4, ratio))

    def predict(self, d: int) -> float:
        if d in self.nodes:
            return self.nodes[d]
        known = [k for k in self.nodes if k < d]
        if not known:
            return 50 * self.branching ** d
        k = max(known)
        return self.nodes[k] * self.branching ** (d - k)

    def deepest_within(self, node_budget: float, max_depth: int,
                       probe_curve: dict[int, int] | None = None, probe_limit: int = 0) -> int:
        """Deepest depth whose predicted cost fits the budget.

        The probe search on THIS position is the best guide (a forcing position
        with few legal moves goes much deeper per node than a quiet middlegame),
        so its own node curve is extrapolated when it has enough points. The
        running model across past searches is the fallback.
        """
        curve = {d: n for d, n in (probe_curve or {}).items() if n < 0.95 * probe_limit}
        ds = sorted(curve)
        if len(ds) >= 4:
            hi, lo = ds[-1], ds[-4]
            b = (curve[hi] / max(1.0, curve[lo])) ** (1 / (hi - lo))
            b = max(1.3, min(4.0, 0.5 * b + 0.5 * self.branching))
            predict = lambda d: curve[d] if d in curve else curve[hi] * b ** (d - hi)  # noqa: E731
        else:
            predict = self.predict
        d = 1
        while d < max_depth and predict(d + 1) <= node_budget:
            d += 1
        return d


class Planner:
    def __init__(self, engine: Engine, cfg: PlannerConfig | None = None):
        self.engine = engine
        self.cfg = cfg or PlannerConfig()
        self.depths = DepthModel()
        self._probe_cache: dict[str, SearchResult] = {}
        self._need_waited: dict[str, float] = {}

    # -- helpers ---------------------------------------------------------
    def _probe(self, fen: str) -> tuple[SearchResult, int]:
        hit = self._probe_cache.get(fen)
        if hit is not None:
            return hit, 0
        r = self.engine.search(fen, nodes=self.cfg.probe_nodes)
        self._probe_cache[fen] = r
        if len(self._probe_cache) > 2000:
            self._probe_cache.clear()
        return r, r.nodes

    def _defender(self, fen: str) -> tuple[str | None, int]:
        """A piece that would get us out of the forced mate, if any (cheapest first)."""
        white = board.side_to_move(fen) == "w"
        spent = 0
        for p in "PNBRQ":
            r, n = self._probe(board.add_to_hand(fen, p if white else p.lower()))
            spent += n
            if not (r.mate is not None and r.mate < 0):
                return p, spent
        return None, spent

    def _needed_piece(self, fen: str) -> tuple[str | None, int]:
        """A piece that would turn the position into a forced mate for us, if any."""
        white = board.side_to_move(fen) == "w"
        spent = 0
        for p in self.cfg.need_order:
            f = board.add_to_hand(fen, p if white else p.lower())
            r, n = (self._probe_sized(f, self.cfg.need_probe_nodes) if self.cfg.need_probe_nodes
                    else self._probe(f))
            spent += n
            if r.mate is not None and r.mate > 0:
                return p, spent
        return None, spent

    # -- the decision ----------------------------------------------------
    def _partner_wp(self, partner_fen: str, partner_color: str) -> float:
        r, _ = self._probe_sized(partner_fen, self.cfg.partner_nodes)
        wp = win_prob(r)
        return wp if board.side_to_move(partner_fen) == partner_color else 1 - wp

    def _probe_sized(self, fen: str, nodes: int) -> tuple[SearchResult, int]:
        key = f"{nodes}|{fen}"
        hit = self._probe_cache.get(key)
        if hit is not None:
            return hit, 0
        r = self.engine.search(fen, nodes=nodes)
        self._probe_cache[key] = r
        return r, r.nodes

    def team_move(self, fen: str, partner_fen: str, nodes: int,
                  partner_need: str | None = None) -> tuple[str | None, SearchResult, str]:
        """Pick the move that is best for the TEAM, not just this board.

        For each of the top candidate moves, follow its first three plies,
        send every captured piece to the board it would really go to, and ask
        how the partner's game looks afterwards. A move that is worse here but
        hands the partner a mating piece (or starves the partner's opponent)
        can win this way: this is how the bot finds a sacrifice for the team.
        """
        cfg = self.cfg
        me = board.side_to_move(fen)
        partner_color = "b" if me == "w" else "w"
        cands = self.engine.search_multipv(fen, cfg.team_candidates, nodes)
        if not cands:
            return None, SearchResult(None), "no candidates"
        best_line, best_r = cands[0]
        base_partner = self._partner_wp(partner_fen, partner_color)
        scored = []
        flows_seen: dict[str, float] = {}
        for line, r in cands:
            # Follow the line until the trades settle (at most 8 plies), so a
            # capture and its recapture both count.
            f, pf = fen, partner_fen
            to_partner, to_their_partner = [], []
            for i, mv in enumerate(line.split()[:8]):
                try:
                    cap = board.captured_piece(f, mv)
                    f = board.play(f, mv)
                except Exception:
                    break
                if cap:
                    (to_partner if i % 2 == 0 else to_their_partner).append(cap.upper())
                elif i >= 2:
                    break
            # Lines with the same piece flow give the partner the same position:
            # score that position once, so noise can't separate identical flows.
            flow = "".join(sorted(to_partner)) + "/" + "".join(sorted(to_their_partner))
            if flow == "/":
                partner = base_partner
            elif flow in flows_seen:
                partner = flows_seen[flow]
            else:
                pf = partner_fen
                for t in to_partner:
                    pf = board.add_to_hand(pf, t if partner_color == "w" else t.lower())
                for t in to_their_partner:
                    pf = board.add_to_hand(pf, t.lower() if partner_color == "w" else t)
                partner = self._partner_wp(pf, partner_color)
                flows_seen[flow] = partner
            bonus = cfg.need_bonus if (partner_need and partner_need in to_partner) else 0.0
            # Losing this board loses the match, so a line where we get mated
            # here is only worth it if the partner mates first.
            if r.mate is not None and r.mate < 0 and partner < 0.99:
                value = 0.0
            else:
                value = win_prob(r) + cfg.partner_weight * partner + bonus
            scored.append((value, line, r, partner))
        top = max(scored, key=lambda x: x[0])
        board_best = scored[0]
        if top[1] != board_best[1] and top[0] > board_best[0] + cfg.team_margin:
            why = (("[need " + partner_need + "] " if partner_need else "") + f"team move {top[1].split()[0]} over {board_best[1].split()[0]}: "
                   f"board {win_prob(top[2]):.2f} vs {win_prob(board_best[2]):.2f}, "
                   f"partner {top[3]:.2f} vs {board_best[3]:.2f}")
            return top[1].split()[0], top[2], why
        return best_line.split()[0], best_r, "board-best move is also team-best"

    def plan(self, fen: str, clocks: Clocks, other_board_capture_gap_ms: float | None = None,
             partner_wp: float | None = None) -> Plan:
        cfg = self.cfg
        if not board.legal_moves(fen):
            return Plan("sit", sit_ms=cfg.sit_quantum_ms, reason="no legal move: wait for a piece")

        probe, spent = self._probe(fen)
        lead = clocks.lead
        # A sit shorter than 100 ms is pointless (and would let float rounding loop forever).
        can_sit = lead > cfg.sit_safety_ms + 100 and clocks.me > 2 * cfg.sit_safety_ms

        # 1. We have a forced mate already: play it, do not burn clock.
        if probe.mate is not None and probe.mate > 0 and probe.bestmove:
            return Plan("move", move=probe.bestmove, reason=f"mate in {probe.mate}", probe_nodes=spent)

        # 2. Classic stall: we are getting mated or lost. Sitting freezes this
        #    board (opponent cannot move, cannot feed their partner) while our
        #    partner plays on, and a defender may arrive.
        #    When we are being mated, moving loses anyway, so the clock lead does
        #    not matter: sit until our own clock gets low. When we are only badly
        #    worse, sitting gives our opponent time to sit back later, so
        #    require a lead.
        mated = probe.mate is not None and probe.mate < 0
        losing = mated or (probe.cp is not None and probe.cp <= cfg.losing_cp)
        hope = partner_wp is None or partner_wp > cfg.stall_needs_hope
        if cfg.allow_stall and mated and hope and clocks.me > cfg.mated_sit_floor_ms + 100:
            need = None
            if cfg.use_signals:
                need, n = self._defender(fen)
                spent += n
            return Plan("sit", sit_ms=min(cfg.sit_quantum_ms, clocks.me - cfg.mated_sit_floor_ms),
                        reason="stall: getting mated, freeze this board", probe_nodes=spent, need=need)
        if cfg.allow_stall and losing and can_sit:
            return Plan("sit", sit_ms=min(cfg.sit_quantum_ms, lead - cfg.sit_safety_ms),
                        reason="stall: losing here, keep the board frozen", probe_nodes=spent)

        # 2b. Partner is winning: freeze this board so nothing here can go
        #     wrong or feed their opponent, while the partner finishes.
        if (cfg.sit_when_partner_wins and partner_wp is not None and not
                (probe.mate is not None and probe.mate > 0) and partner_wp > cfg.sit_when_partner_wins):
            if can_sit:
                return Plan("sit", sit_ms=min(cfg.sit_quantum_ms, lead - cfg.sit_safety_ms),
                            reason="stall: partner is winning, freeze this board", probe_nodes=spent)
            # Partner has a forced mate: sitting costs only my own clock, so sit
            # down to the floor even without a lead.
            if partner_wp >= 0.999 and clocks.me > cfg.mated_sit_floor_ms + 100:
                return Plan("sit", sit_ms=min(cfg.sit_quantum_ms, clocks.me - cfg.mated_sit_floor_ms),
                            reason="stall: partner has mate, freeze this board", probe_nodes=spent)

        # 3. One piece from mate: wait for it if the clocks allow.
        need = None
        if cfg.allow_wait and can_sit and not losing:
            need, n = self._needed_piece(fen)
            spent += n
            if need:
                return Plan("sit", sit_ms=min(cfg.sit_quantum_ms, lead - cfg.sit_safety_ms),
                            reason=f"wait for {need}: mates with it", probe_nodes=spent, need=need)
        elif (cfg.broadcast_need or cfg.need_sit_ms) and not losing:
            need, n = self._needed_piece(fen)
            spent += n
            if need and cfg.need_sit_ms and clocks.me > cfg.mated_sit_floor_ms + 100:
                key = fen.split("[")[0]
                waited = self._need_waited.get(key, 0.0)
                if waited < cfg.need_sit_ms:
                    ms = min(cfg.sit_quantum_ms, cfg.need_sit_ms - waited, clocks.me - cfg.mated_sit_floor_ms)
                    self._need_waited = {key: waited + ms}
                    return Plan("sit", sit_ms=ms, reason=f"wait for {need}: mates with it (no lead)",
                                probe_nodes=spent, need=need)
        if not cfg.broadcast_need:
            need = None

        # 4a. Uniform mode: a move always costs the same clock time, so think as
        #     much as the hardware allows; nothing to budget.
        if cfg.uniform_move_ms:
            return Plan("search", depth=0, node_cap=cfg.think_nodes,
                        reason=f"uniform {cfg.uniform_move_ms:.0f} ms/move: full search", probe_nodes=spent,
                        need=need)

        # 4. Otherwise search. The budget comes from the clocks, then depth from the budget.
        budget = clocks.me / cfg.moves_to_go
        factor = 1 + lead / cfg.lead_scale_ms
        factor = max(cfg.min_factor, min(cfg.max_factor, factor))
        if losing or (probe.mate is not None):
            factor *= 1.3          # critical position, but still capped by the lead factor below
        budget *= factor
        # Hand volatility: if a capture on the other board is due soon, a deep
        # search will finish on a stale hand. Keep it short.
        if cfg.use_volatility and other_board_capture_gap_ms is not None:
            budget = min(budget, max(cfg.min_budget_ms * 4, 0.75 * other_board_capture_gap_ms))
        budget = max(cfg.min_budget_ms, min(budget, 0.25 * clocks.me))
        node_budget = budget * cfg.nps / 1000 - spent
        if node_budget <= cfg.probe_nodes and probe.bestmove:
            return Plan("move", move=probe.bestmove, reason="no time to search deeper", probe_nodes=spent)
        if not cfg.depth_first:
            return Plan("search", depth=0, node_cap=int(node_budget),
                        reason=f"budget {budget:.0f} ms (lead {lead/1000:+.1f} s)", probe_nodes=spent)
        depth = self.depths.deepest_within(node_budget, cfg.max_depth, probe.nodes_by_depth, cfg.probe_nodes)
        return Plan("search", depth=depth, node_cap=int(node_budget * 1.5),
                    reason=f"budget {budget:.0f} ms (lead {lead/1000:+.1f} s) -> depth {depth}",
                    probe_nodes=spent)

    def execute(self, fen: str, plan: Plan) -> SearchResult:
        r = self.engine.search(fen, depth=plan.depth, nodes=plan.node_cap)
        self.depths.update(r.nodes_by_depth)
        return r
