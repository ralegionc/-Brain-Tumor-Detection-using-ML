"""Round 10, arm NG: additive attention gates (Oktay et al. 2018) on the skip connections of
nnU-Net's U-Net, the 3D form of the round 1 gates (seg/models.py AttentionGate).

add_gates(net) gives the decoder one gate per skip connection. Gate s takes the skip that decoder
stage s concatenates and, as its gating signal, the coarser input that stage upsamples. The skip
is multiplied by sigmoid(psi(relu(Wx x + Wg g))) before the concatenation. The gates are
registered submodules, so they are trained, saved and loaded with the network.
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class Gate(nn.Module):
    def __init__(self, skip_ch, gate_ch, conv_op):
        super().__init__()
        inter = max(skip_ch // 2, 8)
        self.wx = conv_op(skip_ch, inter, 1, bias=False)
        self.wg = conv_op(gate_ch, inter, 1, bias=True)
        self.psi = conv_op(inter, 1, 1, bias=True)
        self.keep = False  # probe only: keep the last coefficients
        self.last_alpha = None

    def forward(self, x, g):
        mode = "trilinear" if x.dim() == 5 else "bilinear"
        g = F.interpolate(self.wg(g), size=x.shape[2:], mode=mode, align_corners=False)
        alpha = torch.sigmoid(self.psi(F.relu(self.wx(x) + g)))
        self.last_alpha = alpha.detach() if self.keep else None
        return x * alpha


def gated_forward(self, skips):
    """UNetDecoder.forward (dynamic_network_architectures 0.4) with the skip gated."""
    lres_input = skips[-1]
    seg_outputs = []
    for s in range(len(self.stages)):
        x = self.transpconvs[s](lres_input)
        x = torch.cat((x, self.gates[s](skips[-(s + 2)], lres_input)), 1)
        x = self.stages[s](x)
        if self.deep_supervision:
            seg_outputs.append(self.seg_layers[s](x))
        elif s == (len(self.stages) - 1):
            seg_outputs.append(self.seg_layers[-1](x))
        lres_input = x
    seg_outputs = seg_outputs[::-1]
    return seg_outputs if self.deep_supervision else seg_outputs[0]


def add_gates(net):
    enc, dec = net.encoder, net.decoder
    ch = list(enc.output_channels)
    dec.gates = nn.ModuleList([Gate(ch[-(s + 2)], ch[-(s + 1)], enc.conv_op) for s in range(len(dec.stages))])
    dec.forward = types.MethodType(gated_forward, dec)
    return net


def finest_gate(net):
    return net.decoder.gates[-1]
