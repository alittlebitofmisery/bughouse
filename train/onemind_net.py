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

    def forward(self, *inp):
        """Returns policy logits (N, 2, moves), match-win logit (N), per-board engine-eval logits (N, 2)."""
        x = self.blocks(self.stem(self.planes(*inp)))
        n = x.shape[0] // 2
        pol = self.policy(x).reshape(n, 2, -1)
        s = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        ev = self.board_eval(s).view(n, 2)
        # A one-board net judges the match from each board alone; the two guesses are averaged.
        v = self.value(s.view(n, -1))[:, 0] if self.cfg["cross"] else self.value(s).view(n, 2).mean(1)
        return pol, v, ev


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = OneMind(**ck["cfg"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval()
