"""Turns a one-mind net (.pt) into the file the play page loads.

    python3 play/export_net.py models/onemind_selfplay3.pt play/net.txt
"""
import base64
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from onemind_net import load  # noqa: E402


def export(path: str, out: str) -> None:
    net = load(path).float()
    parts = []

    def conv(c, bn=None):               # batch norm is folded into the layer before it
        w = c.weight.detach().numpy().astype(np.float64)
        b = np.zeros(w.shape[0]) if c.bias is None else c.bias.detach().numpy().astype(np.float64)
        if bn is not None:
            k = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
            w, b = w * k[:, None, None, None], (b - bn.running_mean.numpy()) * k + bn.bias.detach().numpy()
        parts.extend((w, b))

    def lin(m):
        parts.extend((m.weight.detach().numpy(), m.bias.detach().numpy()))

    conv(net.stem[0], net.stem[1])
    lin(net.clock_in[0]); lin(net.clock_in[2])
    lin(net.gap_in[0]); lin(net.gap_in[2])
    for b in net.blocks:
        conv(b.c1, b.b1); conv(b.c2, b.b2)
        lin(b.mix[0]); lin(b.mix[2])
    conv(net.policy[0]); conv(net.policy[2])
    lin(net.value[0]); lin(net.value[2])
    lin(net.think[0]); lin(net.think[2])
    flat = np.concatenate([np.asarray(p).ravel() for p in parts])
    if np.abs(flat).max() > 65000:
        raise ValueError("a weight is too large for a 16-bit float")
    data = b"BHN2" + struct.pack("<3i", net.cfg["ch"], net.cfg["blocks"], int(net.cfg["cross"])) + flat.astype("<f2").tobytes()
    with open(out, "wb") as f:           # as text, because an artifact page may not load binary files of its own
        f.write(base64.b64encode(data))
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, {net.cfg}")


if __name__ == "__main__":
    export(*sys.argv[1:3])
