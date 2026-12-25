"""The one-mind network (PyTorch): both boards in, moves for both boards and the match result out.

The same convolution layers read each board. After every block the boards
exchange a summary of themselves, so what happens on one can change the move
suggested on the other. `cross=False` cuts that exchange (and hides the other
board's clocks): a one-board net of the same size, to measure what the second board adds.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PLANES = 69
N_THINK = 4              # instant, normal, long, sit
IN = 12 + 10 + 4 + 1 + 4


class Block(nn.Module):
    def __init__(self, ch, cross):
        super().__init__()
        self.cross = cross
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.mix = nn.Sequential(nn.Linear(ch * (4 if cross else 2), ch), nn.ReLU(), nn.Linear(ch, 2 * ch))

    def forward(self, x):                       # x: (2N, ch, 8, 8), boards A and B alternating
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1)
        if self.cross:
            other = s.view(-1, 2, s.shape[1]).flip(1).reshape(s.shape)
            s = torch.cat([s, other], 1)
        g, b = self.mix(s).chunk(2, 1)
        return F.relu(x + y * torch.sigmoid(g)[:, :, None, None] + b[:, :, None, None])


class OneMind(nn.Module):
    def __init__(self, ch=64, blocks=6, cross=True):
        super().__init__()
        self.cfg = dict(ch=ch, blocks=blocks, cross=cross)
        self.stem = nn.Sequential(nn.Conv2d(IN, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(ch, cross) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, N_PLANES, 1))
        self.value = nn.Sequential(nn.Linear(4 * ch if cross else 2 * ch, 128), nn.ReLU(), nn.Linear(128, 1))
        # Clocks: low time matters far more than the same difference at full time, so the net also sees
        # each clock through a curve. Starts at zero effect, so older weights carry over unchanged.
        self.clock_in = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, ch))
        nn.init.zeros_(self.clock_in[2].weight); nn.init.zeros_(self.clock_in[2].bias)
        # How long the team can sit on each board (see gaps), and how long the other team can. Also starts at zero.
        self.gap_in = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, ch))
        nn.init.zeros_(self.gap_in[2].weight); nn.init.zeros_(self.gap_in[2].bias)
        self.think = nn.Sequential(nn.Linear(2 * ch, 64), nn.ReLU(), nn.Linear(64, N_THINK))   # how long to spend
        self.board_eval = nn.Sequential(nn.Linear(2 * ch, 64), nn.ReLU(), nn.Linear(64, 1))

    def planes(self, sq, hand, castle, clock, team_move):
        """Each argument starts (N, 2, ...), as made by bughouse_bot.onemind.team_view."""
        n = sq.shape[0]
        sq = sq.reshape(2 * n, 64).long()
        pcs = F.one_hot(sq, 13)[..., 1:].permute(0, 2, 1).reshape(2 * n, 12, 8, 8).float()
        clk = clock.float() / 60000
        other = clk.flip(1)
        if not self.cfg["cross"]:
            other = torch.zeros_like(other)
        flat = torch.cat([hand.float().clamp(max=4) / 4, castle.float(), team_move.float()[..., None], clk, other], 2)
        return torch.cat([pcs, flat.reshape(2 * n, -1, 1, 1).expand(-1, -1, 8, 8)], 1)

    def clocks(self, clock):
        c = clock.float()
        c = torch.cat([c, c.flip(1) if self.cfg["cross"] else torch.full_like(c, 60000)], 2)      # (N, 2, 4)
        f = torch.cat([(c / 60000).clamp(max=4), torch.exp(-c.clamp(min=0) / 3000), torch.exp(-c.clamp(min=0) / 15000)], 2)
        return self.clock_in(f).reshape(-1, self.cfg["ch"], 1, 1)

    def gaps(self, clock, team_move):
        """One gap for each board: the team's clock there minus the clock of the opponent on the other board.
        While a player sits, their clock runs all the time and that opponent's only on the opponent's own moves,
        so the gap is the time the partner can still spend before the sitting player would run out first."""
        def one(me, opp):                                           # clocks as (N, 2): this side's, the other side's
            gap, pace = me - opp.flip(1), (me.flip(1) / 35).clamp(min=100)       # pace: what a move costs the partner
            return torch.stack([gap / 60000, torch.tanh(gap / 2000), torch.tanh(gap / 10000), (gap / pace / 40).clamp(-1, 1)], 2)
        c, turn = clock.float(), team_move.float()[..., None]
        f = torch.cat([one(c[:, :, 0], c[:, :, 1]), one(c[:, :, 1], c[:, :, 0]), turn, turn.flip(1)], 2)
        if not self.cfg["cross"]:
            f = torch.zeros_like(f)
        return self.gap_in(f).reshape(-1, self.cfg["ch"], 1, 1)

    def forward(self, *inp):
        """Returns policy logits (N, 2, moves), match-win logit (N), per-board engine-eval logits (N, 2)
        and per-board think-time logits (N, 2, N_THINK)."""
        x = self.blocks(self.stem(self.planes(*inp)) + self.clocks(inp[3]) + self.gaps(inp[3], inp[4]))
        n = x.shape[0] // 2
        pol = self.policy(x).reshape(n, 2, -1)
        s = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        ev = self.board_eval(s).view(n, 2)
        # A one-board net judges the match from each board alone; the two guesses are averaged.
        v = self.value(s.view(n, -1))[:, 0] if self.cfg["cross"] else self.value(s).view(n, 2).mean(1)
        return pol, v, ev, self.think(s).view(n, 2, N_THINK)


def load_weights(net, state):
    """Also accepts nets saved before the clock, gap and think-time layers existed."""
    missing, unexpected = net.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith(("clock_in.", "gap_in.", "think."))] + list(unexpected)
    if bad:
        raise ValueError(f"weights do not fit this net: {bad[:3]}")


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = OneMind(**ck["cfg"])
    load_weights(net, ck["model"])
    return net.to(device).eval()
