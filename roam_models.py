"""
roam_models.py
Synthesis network shared by every method: a dilated residual encoder over the 9.92-s radio window followed by a
three-level 1-D U-Net on the last 8 s. All normalisation layers are batch normalisation, so that test-time
adaptation can act on them alone. MixStyle (feature-statistics mixing) is the domain-generalisation baseline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

T_OUT = 400


class MixStyle(nn.Module):
    """Mixes per-instance channel statistics between samples of a batch during training (Zhou et al.)."""
    def __init__(self, p=0.5, alpha=0.1):
        super().__init__()
        self.p, self.beta = p, torch.distributions.Beta(alpha, alpha)

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p:
            return x
        B = x.shape[0]
        mu = x.mean(-1, keepdim=True)
        sd = (x.var(-1, keepdim=True) + 1e-6).sqrt()
        xn = (x - mu.detach()) / sd.detach()
        lam = self.beta.sample((B, 1, 1)).to(x)
        perm = torch.randperm(B)
        mu2 = lam * mu + (1 - lam) * mu[perm]
        sd2 = lam * sd + (1 - lam) * sd[perm]
        return xn * sd2 + mu2


class ResBN(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d)
        self.n = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n(self.c1(x))))


class Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1 = nn.Conv1d(ci, co, 5, padding=2)
        self.n1 = nn.BatchNorm1d(co)
        self.c2 = nn.Conv1d(co, co, 5, padding=2)
        self.n2 = nn.BatchNorm1d(co)
        self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = F.gelu(self.n2(self.c2(h)))
        return h + self.skip(x)


class UNetBN(nn.Module):
    def __init__(self, ci, base=16):
        super().__init__()
        ch = [base, 2 * base, 4 * base]
        self.d0, self.d1, self.mid = Block(ci, ch[0]), Block(ch[0], ch[1]), Block(ch[1], ch[2])
        self.u1, self.u0 = Block(ch[2] + ch[1], ch[1]), Block(ch[1] + ch[0], ch[0])
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x):
        h0 = self.d0(x)
        h1 = self.d1(F.avg_pool1d(h0, 2))
        m = self.mid(F.avg_pool1d(h1, 2))
        u1 = self.u1(torch.cat([F.interpolate(m, scale_factor=2), h1], 1))
        u0 = self.u0(torch.cat([F.interpolate(u1, scale_factor=2), h0], 1))
        return self.out(u0).squeeze(1)


class SynthNet(nn.Module):
    def __init__(self, cin, C=32, base=16, mixstyle=False):
        super().__init__()
        self.inp = nn.Conv1d(cin, C, 7, padding=3)
        self.n0 = nn.BatchNorm1d(C)
        self.blocks = nn.ModuleList([ResBN(C, d) for d in (1, 2, 4, 8, 16)])
        self.mix = MixStyle() if mixstyle else None
        self.unet = UNetBN(C, base)

    def forward(self, x):
        h = F.gelu(self.n0(self.inp(x)))
        for i, b in enumerate(self.blocks):
            h = b(h)
            if self.mix is not None and i < 2:
                h = self.mix(h)
        return self.unet(h[..., -T_OUT:])


def bn_params(net):
    """Affine parameters of every batch-normalisation layer (the only parameters test-time adaptation updates)."""
    ps = []
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            ps += [m.weight, m.bias]
    return ps
