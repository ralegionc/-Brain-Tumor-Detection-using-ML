"""U-Net style segmenters on ImageNet encoders (VGG-16, VGG-19, InceptionV3),
with optional additive attention gates on the skip connections (Oktay et al. 2018)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from . import ROOT  # noqa: F401  (sets TORCH_HOME)


class VGGEncoder(nn.Module):
    def __init__(self, name, pretrained=True, in_ch=3):
        super().__init__()
        # batch-norm variants of VGG-16/19 train far more stably with a fresh decoder
        ctor = {"vgg16": tvm.vgg16_bn, "vgg19": tvm.vgg19_bn}[name]
        weights = "DEFAULT" if pretrained else None
        feats = ctor(weights=weights).features
        if in_ch != 3:  # 2.5D: neighbour slices start with zero weights, so training starts from the 2D net
            old, new = feats[0], nn.Conv2d(in_ch, 64, 3, padding=1)
            with torch.no_grad():
                new.weight.zero_()
                c = (in_ch - 3) // 2
                new.weight[:, c:c + 3] = old.weight
                new.bias.copy_(old.bias)
            feats[0] = new
        # tap the ReLU before each max-pool: strides 1, 2, 4, 8, 16
        pools = [i for i, m in enumerate(feats) if isinstance(m, nn.MaxPool2d)]
        taps = [p - 1 for p in pools][:5]
        self.stages = nn.ModuleList()
        start = 0
        for t in taps:
            self.stages.append(feats[start:t + 1])
            start = t + 1
        self.channels = [64, 128, 256, 512, 512]

    def forward(self, x):
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x)
        return out


class InceptionEncoder(nn.Module):
    """torchvision InceptionV3 cut into five stages at strides 2, 4, 8, 16, 32.
    Its valid-padded stems give odd sizes, so the decoder resizes to each skip."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        m = tvm.inception_v3(weights=weights, aux_logits=True, init_weights=not pretrained)
        self.stages = nn.ModuleList([
            nn.Sequential(m.Conv2d_1a_3x3, m.Conv2d_2a_3x3, m.Conv2d_2b_3x3),
            nn.Sequential(m.maxpool1, m.Conv2d_3b_1x1, m.Conv2d_4a_3x3),
            nn.Sequential(m.maxpool2, m.Mixed_5b, m.Mixed_5c, m.Mixed_5d),
            nn.Sequential(m.Mixed_6a, m.Mixed_6b, m.Mixed_6c, m.Mixed_6d, m.Mixed_6e),
            nn.Sequential(m.Mixed_7a, m.Mixed_7b, m.Mixed_7c),
        ])
        self.channels = [64, 192, 288, 768, 2048]

    def forward(self, x):
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x)
        return out


class AttentionGate(nn.Module):
    """Additive attention: alpha = sigmoid(psi(relu(Wx x + Wg g))), skip * alpha."""

    def __init__(self, skip_ch, gate_ch, inter_ch):
        super().__init__()
        self.wx = nn.Conv2d(skip_ch, inter_ch, 1, bias=False)
        self.wg = nn.Conv2d(gate_ch, inter_ch, 1, bias=True)
        self.psi = nn.Conv2d(inter_ch, 1, 1, bias=True)
        self.last_alpha = None
        self.ablate = None  # test-time only: "mean" keeps each map's per-slice mean, "ones" opens the gate

    def forward(self, x, g):
        g = F.interpolate(self.wg(g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        alpha = torch.sigmoid(self.psi(F.relu(self.wx(x) + g)))
        self.last_alpha = alpha.detach()
        self.alpha = alpha if self.training else None  # round 8: kept with its graph for gate supervision
        if self.ablate == "mean":
            alpha = alpha.mean((-2, -1), keepdim=True)
        elif self.ablate == "ones":
            alpha = torch.ones_like(alpha)
        return x * alpha


def zero_conv(cin, cout):
    c = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(c.weight)
    nn.init.zeros_(c.bias)
    return c


class MirrorBlock(nn.Module):
    """Round 8, arm M: each position attends over a win x win window around its left-right mirror
    position (the stored slices have the left-right axis first, dim -2). The block adds a
    zero-initialised 1x1 convolution of [own value minus matched mirror value, matched mirror value],
    so a fresh block leaves the features unchanged."""

    def __init__(self, ch, win=5):
        super().__init__()
        d = min(ch, 64)
        self.q, self.k, self.v = (nn.Conv2d(ch, d, 1) for _ in range(3))
        self.out = zero_conv(2 * d, ch)
        self.win, self.d = win, d
        self.off = False  # test-time ablation: skip the block
        self.last_attn = None

    def forward(self, f):
        if self.off:
            return f
        B, _, H, W = f.shape
        fm = f.flip(-2)
        q, own = self.q(f), self.v(f)
        unf = lambda t: F.unfold(t, self.win, padding=self.win // 2).view(B, self.d, self.win ** 2, H, W)
        k, v = unf(self.k(fm)), unf(self.v(fm))
        a = torch.softmax((q[:, :, None] * k).sum(1) / math.sqrt(self.d), 1)  # (B, win^2, H, W)
        self.last_attn = a.detach()
        m = (a[:, None] * v).sum(2)
        return f + self.out(torch.cat([own - m, m], 1))


class SliceAttention(nn.Module):
    """Round 8, arm Z: each pixel of the centre slice attends over the same pixel in the centre slice
    and its two neighbours; the result is added through a zero-initialised 1x1 convolution."""

    def __init__(self, ch, fixed=False):
        """fixed: round 9 arm A, every slice weighted one third (no queries or keys)."""
        super().__init__()
        d = min(ch, 64)
        self.fixed = fixed
        if not fixed:
            self.q, self.k = nn.Conv2d(ch, d, 1), nn.Conv2d(ch, d, 1)
        self.v = nn.Conv2d(ch, d, 1)
        self.out = zero_conv(d, ch)
        self.d = d
        self.last_attn = None

    def forward(self, fs):
        """fs: (B, 3, C, H, W), slice order below, centre, above; returns the centre's new features."""
        B, S, C, H, W = fs.shape
        flat = fs.reshape(B * S, C, H, W)
        v = self.v(flat).view(B, S, self.d, H, W)
        centre = fs[:, 1]
        if self.fixed:
            a = torch.full((B, S, H, W), 1 / S, device=fs.device, dtype=v.dtype)
        else:
            k = self.k(flat).view(B, S, self.d, H, W)
            q = self.q(centre)
            a = torch.softmax((q[:, None] * k).sum(2) / math.sqrt(self.d), 1)  # (B, 3, H, W)
        self.last_attn = a.detach()
        return centre + self.out((a[:, :, None] * v).sum(1))


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, attention):
        super().__init__()
        self.gate = AttentionGate(skip_ch, in_ch, max(skip_ch // 2, 16)) if attention else None
        self.conv = conv_block(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        if self.gate is not None:
            skip = self.gate(skip, x)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class SegNet(nn.Module):
    def __init__(self, encoder="vgg16", attention=False, pretrained=True, dec_ch=(256, 128, 64, 32), prior=0.02,
                 in_scale=1, in_ch=3, mirror=False, slice_attn=False, slice_avg=False, out_ch=1):
        super().__init__()
        assert not (slice_attn and in_ch != 9), "slice attention takes three stacked slices (9 channels)"
        self.slice_attn = slice_attn
        if slice_attn:
            in_ch = 3  # the shared encoder sees one slice at a time
        self.in_scale = in_scale  # upsample the input this much inside the net; output keeps input size
        if encoder.startswith("vgg"):
            self.encoder = VGGEncoder(encoder, pretrained, in_ch)
        elif encoder == "inceptionv3":
            assert in_ch == 3, "2.5D is only set up for VGG encoders"
            self.encoder = InceptionEncoder(pretrained)
        else:
            raise ValueError(encoder)
        ch = self.encoder.channels
        # mirror blocks at strides 4, 8 and 16 (encoder levels 2 to 4, 0-based); slice attention at every level
        self.mirror = nn.ModuleDict({str(i): MirrorBlock(ch[i]) for i in (2, 3, 4)}) if mirror else None
        self.sattn = nn.ModuleList([SliceAttention(c, slice_avg) for c in ch]) if slice_attn else None
        self.blocks = nn.ModuleList()
        prev = ch[-1]
        for skip_ch, dch in zip(reversed(ch[:-1]), dec_ch):
            self.blocks.append(DecoderBlock(prev, skip_ch, dch, attention))
            prev = dch
        self.head = nn.Conv2d(prev, out_ch, 1)  # round 9: 3 outputs = whole tumour, core, enhancing
        # start at the tumour prior (~2% of pixels) instead of p = 0.5; with a zero bias,
        # background that the decoder maps to near-zero features is stuck near p = 0.3
        # for hundreds of steps (Lin et al. 2017, focal loss prior init)
        nn.init.constant_(self.head.bias, math.log(prior / (1 - prior)))
        self.encoder_name, self.attention = encoder, attention

    def forward(self, x):
        size = x.shape[-2:]
        if self.in_scale != 1:
            x = F.interpolate(x, scale_factor=self.in_scale, mode="bilinear", align_corners=False)
        if self.slice_attn:
            B = x.shape[0]
            feats = self.encoder(x.reshape(B * 3, 3, *x.shape[-2:]))
            feats = [sa(f.reshape(B, 3, *f.shape[1:])) for sa, f in zip(self.sattn, feats)]
        else:
            feats = self.encoder(x)
        if self.mirror is not None:
            feats = [self.mirror[str(i)](f) if str(i) in self.mirror else f for i, f in enumerate(feats)]
        y = feats[-1]
        for blk, skip in zip(self.blocks, reversed(feats[:-1])):
            y = blk(y, skip)
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)

    def attention_maps(self):
        """Gate coefficients from the last forward pass, finest first."""
        return [b.gate.last_alpha for b in reversed(self.blocks) if b.gate is not None]

    def gate_alphas(self):
        """Gate coefficients with their graph (training only), finest first."""
        return [b.gate.alpha for b in reversed(self.blocks) if b.gate is not None]


def from_config(cfg, pretrained=False):
    """Build the network a run's config.json describes (older configs lack the round 8 keys)."""
    ctx = cfg.get("context", 0)
    return SegNet(cfg["encoder"], cfg["attention"], pretrained=pretrained, in_scale=cfg.get("in_scale", 1),
                  in_ch=3 + 6 * ctx, mirror=cfg.get("mirror", False), slice_attn=cfg.get("slice_attn", False),
                  slice_avg=cfg.get("slice_avg", False), out_ch=3 if cfg.get("target") == "reg" else 1)
