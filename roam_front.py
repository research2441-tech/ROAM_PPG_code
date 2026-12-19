"""
roam_front.py
Input front ends and the reflection-geometry augmentation, all vectorised in PyTorch on batches of sanitised
CSI-ratio windows Q of shape (B, K, T) (complex64, 50 Hz).

csi_input      Radio-PPG style input: 4-s moving-average removal and per-subcarrier RMS scaling (real, imag).
decompose      Static/dynamic decomposition per subcarrier: algebraic circle fit of the CSI-ratio trajectory
               (static centre c_k, dynamic radius r_k), unwrapped dynamic phase phi_k(t) and noise level.
msf_input      Motion-separation front end: dynamic phase split by a 1.2-s running median into a macro-motion
               component (respiration, sway, repositioning) and a cardiac-band micro-displacement component;
               micro channels are sign-aligned, weighted by reliability and scale-normalised; two macro
               channels (macro displacement and macro speed) are appended.
rga            Reflection-geometry augmentation: re-renders a measured window at a larger range, a more oblique
               chest orientation, in a different static multipath profile and with added radial body motion,
               restoring the additive noise power so that the dynamic-to-noise ratio falls as physics dictates.
"""
import math
import torch
import torch.nn.functional as F

FS = 50
LAM = 3e8 / 5.23e9
MED_W = 61          # 1.22-s running median
EPS = 1e-8


def _movavg(x, k):
    """Centred moving average along the last axis with edge replication; x real (B, K, T)."""
    B, K, T = x.shape
    xp = F.pad(x.reshape(B * K, 1, T), (k // 2, k - 1 - k // 2), mode="replicate")
    return F.avg_pool1d(xp, k, stride=1).reshape(B, K, T)


def _runmed(x, k=MED_W):
    B, K, T = x.shape
    xp = F.pad(x.reshape(B * K, 1, T), (k // 2, k // 2), mode="replicate").reshape(B, K, T + 2 * (k // 2))
    return xp.unfold(-1, k, 1).median(-1).values


def csi_input(Q):
    re, im = Q.real, Q.imag
    re = re - _movavg(re, 200)
    im = im - _movavg(im, 200)
    s = torch.sqrt((re ** 2 + im ** 2).mean(-1, keepdim=True)) + EPS
    return torch.cat([re / s, im / s], 1)


def _wrap(p):
    return torch.remainder(p + math.pi, 2 * math.pi) - math.pi


def decompose(Q):
    """Returns centre c (B,K) complex, radius r (B,K), unwrapped phase phi (B,K,T), noise std sig (B,K)."""
    x, y = Q.real.double(), Q.imag.double()
    mx, my = x.mean(-1, keepdim=True), y.mean(-1, keepdim=True)
    u, v = x - mx, y - my
    s = torch.sqrt((u ** 2 + v ** 2).mean(-1, keepdim=True)) + EPS
    u, v = u / s, v / s
    A = torch.stack([u, v, torch.ones_like(u)], -1)
    b = -(u ** 2 + v ** 2)
    AtA = A.transpose(-1, -2) @ A + 1e-6 * torch.eye(3, dtype=A.dtype)
    Atb = (A.transpose(-1, -2) @ b.unsqueeze(-1)).squeeze(-1)
    sol = torch.linalg.solve(AtA, Atb)
    cu, cv = -sol[..., 0] / 2, -sol[..., 1] / 2
    rad2 = cu ** 2 + cv ** 2 - sol[..., 2]
    rad = torch.sqrt(torch.clamp(rad2, min=0))
    ok = (rad2 > 0) & (rad < 10.0) & (rad > 0.3)
    cu = torch.where(ok, cu, torch.zeros_like(cu))
    cv = torch.where(ok, cv, torch.zeros_like(cv))
    c = torch.complex((mx.squeeze(-1) + cu * s.squeeze(-1)), (my.squeeze(-1) + cv * s.squeeze(-1)))
    D = Q.to(torch.complex128) - c.unsqueeze(-1)
    ang = torch.angle(D)
    dphi = _wrap(ang[..., 1:] - ang[..., :-1])
    phi = torch.cat([torch.zeros_like(ang[..., :1]), torch.cumsum(dphi, -1)], -1)
    phi = -phi                                   # phase grows with the echo path length
    r = D.abs().mean(-1)
    d2 = Q[..., 2:] - 2 * Q[..., 1:-1] + Q[..., :-2]
    # robust white-noise std from second differences (median absolute value per real/imaginary part; sparse
    # cardiac edges and motion transients do not bias it)
    mad = 0.5 * (d2.real.abs().median(-1).values + d2.imag.abs().median(-1).values)
    sig = math.sqrt(2.0) * 1.4826 * mad / math.sqrt(6.0) + EPS
    return c.to(torch.complex64), r.float(), phi.float(), sig.float()


def csi_macro(Q):
    """CSI input plus the two macro-motion channels of the motion-separation front end."""
    return torch.cat([csi_input(Q), msf_input(Q)[:, -2:]], 1)


def msf_hyb(Q):
    """Front end used by ROAM-PPG: detrended CSI ratio (32) + motion-separated micro (16) and macro (2) channels."""
    return torch.cat([csi_input(Q), msf_input(Q)], 1)


def msf_lin(Q, macro_ch=True, return_parts=False):
    """Variant: complex micro component by robust (running-median) detrending of real and imaginary parts."""
    re, im = Q.real, Q.imag
    re = re - _movavg(_runmed(re), 9)
    im = im - _movavg(_runmed(im), 9)
    s = torch.sqrt((re ** 2 + im ** 2).mean(-1, keepdim=True)) + EPS
    feats = [re / s, im / s]
    if macro_ch:
        c, r, phi, sig = decompose(Q)
        phi = phi - phi.mean(-1, keepdim=True)
        macro = _movavg(_runmed(phi), 9)
        w = r ** 2 / (r ** 2 + 16 * sig ** 2)
        mac = (macro * w.unsqueeze(-1)).sum(1, keepdim=True) / (w.sum(1, keepdim=True).unsqueeze(-1) + EPS)
        mac_d = mac - mac.mean(-1, keepdim=True)
        speed = _movavg(torch.abs(F.pad(mac[..., 1:] - mac[..., :-1], (1, 0))) * FS, 25)
        feats += [mac_d / math.pi, torch.log1p(speed)]
    return torch.cat(feats, 1)


def msf_cplx(Q, return_parts=False):
    """Variant: complex micro component obtained by de-rotating the dynamic part by its macro phase."""
    c, r, phi, sig = decompose(Q)
    phi = phi - phi.mean(-1, keepdim=True)
    macro = _movavg(_runmed(phi), 9)
    D = Q - c.unsqueeze(-1)
    amp = _movavg(_runmed(D.abs()), 9)
    Dm = D * torch.exp(1j * macro) / (amp + EPS)           # macro rotation and slow amplitude removed (phi = -angle)
    Dm = Dm - Dm.mean(-1, keepdim=True)
    w = r ** 2 / (r ** 2 + 16 * sig ** 2)
    re, im = Dm.real * w.unsqueeze(-1), Dm.imag * w.unsqueeze(-1)
    scale = torch.sqrt((re ** 2 + im ** 2).mean(-1)).median(1).values[:, None, None] + 1e-4
    wsum = w.sum(1, keepdim=True) + EPS
    mac = (macro * w.unsqueeze(-1)).sum(1, keepdim=True) / wsum.unsqueeze(-1)
    mac_d = mac - mac.mean(-1, keepdim=True)
    speed = _movavg(torch.abs(F.pad(mac[..., 1:] - mac[..., :-1], (1, 0))) * FS, 25)
    return torch.cat([re / scale, im / scale, mac_d / math.pi, torch.log1p(speed)], 1)


def msf_input(Q, return_parts=False):
    c, r, phi, sig = decompose(Q)
    phi = phi - phi.mean(-1, keepdim=True)
    macro = _movavg(_runmed(phi), 9)
    micro = phi - macro
    micro = micro - micro.mean(-1, keepdim=True)
    w = r ** 2 / (r ** 2 + 16 * sig ** 2)                      # reliability of each subcarrier's phase
    # sign alignment against the most reliable subcarrier (all subcarriers see the same displacement)
    ref = phi.gather(1, w.argmax(1)[:, None, None].expand(-1, 1, phi.shape[-1]))
    sgn = torch.sign((phi * ref).sum(-1, keepdim=True) + EPS)
    micro = micro * sgn
    macro = macro * sgn
    mw = micro * w.unsqueeze(-1)
    scale = mw.std(-1).median(1).values[:, None, None] + 1e-4
    micro_n = mw / scale
    wsum = w.sum(1, keepdim=True) + EPS
    mac = (macro * w.unsqueeze(-1)).sum(1, keepdim=True) / wsum.unsqueeze(-1)
    mac_d = mac - mac.mean(-1, keepdim=True)
    speed = torch.abs(F.pad(mac[..., 1:] - mac[..., :-1], (1, 0))) * FS
    speed = _movavg(speed, 25)
    feats = torch.cat([micro_n, mac_d / math.pi, torch.log1p(speed)], 1)
    if return_parts:
        return feats, dict(c=c, r=r, phi=phi, sig=sig, micro=micro, macro=macro, w=w, mac=mac)
    return feats


# ---------------------------------------------------------------- reflection-geometry augmentation
def _lowpass_noise(B, T, fc, gen):
    """Zero-mean unit-std noise low-passed at fc (Hz) via FFT shaping."""
    x = torch.randn(B, T + 256, generator=gen)
    X = torch.fft.rfft(x, dim=-1)
    f = torch.fft.rfftfreq(T + 256, 1 / FS)
    X = X * (f <= fc).float()
    y = torch.fft.irfft(X, n=T + 256, dim=-1)[:, 128:128 + T]
    return y / (y.std(-1, keepdim=True) + EPS)


def _band_noise(B, T, lo, hi, gen):
    x = torch.randn(B, T + 256, generator=gen)
    X = torch.fft.rfft(x, dim=-1)
    f = torch.fft.rfftfreq(T + 256, 1 / FS)
    X = X * ((f >= lo) & (f <= hi)).float()
    y = torch.fft.irfft(X, n=T + 256, dim=-1)[:, 128:128 + T]
    return y / (y.std(-1, keepdim=True) + EPS)


def synth_macro(B, T, gen):
    """Random radial body motion (metres) for a batch: sway, transient bursts, repositioning steps, talking jitter."""
    lvl = torch.randint(0, 3, (B,), generator=gen)                     # 0 none, 1 light, 2 heavy
    t = torch.arange(T).float()
    m = torch.zeros(B, T)
    sway = torch.tensor([0.0, 1.5e-3, 3e-3])[lvl] * torch.rand(B, generator=gen) * 1.5
    m += sway[:, None] * _lowpass_noise(B, T, 0.25, gen)
    # one transient burst and, at the heavy level, one step per window with some probability
    for prob, amp_lo, amp_hi in ((torch.tensor([0.0, 0.4, 0.6])[lvl], 2e-3, 15e-3),):
        hit = torch.rand(B, generator=gen) < prob
        c = torch.rand(B, generator=gen) * T
        L = (1.0 + 2.0 * torch.rand(B, generator=gen)) * FS
        win = torch.clamp(1 - ((t[None, :] - c[:, None]) / (L[:, None] / 2)) ** 2, min=0)
        a = amp_lo + (amp_hi - amp_lo) * torch.rand(B, generator=gen)
        m += hit[:, None] * a[:, None] * win * _band_noise(B, T, 0.5, 3.0, gen)
    hit = (lvl == 2) & (torch.rand(B, generator=gen) < 0.4)
    c = torch.rand(B, generator=gen) * T
    L = (1.0 + torch.rand(B, generator=gen)) * FS
    ramp = torch.clamp((t[None, :] - c[:, None]) / L[:, None], 0, 1)
    ramp = 0.5 - 0.5 * torch.cos(math.pi * ramp)
    sh = (5e-3 + 20e-3 * torch.rand(B, generator=gen)) * (2 * (torch.rand(B, generator=gen) < 0.5).float() - 1)
    m += hit[:, None] * sh[:, None] * ramp
    talk = (lvl == 2) & (torch.rand(B, generator=gen) < 0.5)
    m += talk[:, None] * (0.1e-3 + 0.15e-3 * torch.rand(B, generator=gen))[:, None] * _band_noise(B, T, 1.0, 5.0, gen)
    return m


def rga(Q, R_src, th_src, gen, r_max=3.5, th_max=70.0, p_geo=0.5, p_th=0.3, p_room=0.3, p_mot=0.3, extra_db=1.0):
    """
    Q: (B,K,T) complex CSI-ratio windows; R_src (m), th_src (deg): nominal geometry of each source window.
    Returns perturbed windows with the same shape.
    """
    B, K, T = Q.shape
    c, r, phi, sig = decompose(Q)
    D = Q - c.unsqueeze(-1)
    geo = torch.rand(B, generator=gen) < p_geo
    # log-uniform range between the source range and r_max (only shifts that weaken the echo)
    Rn = R_src * torch.exp(torch.rand(B, generator=gen) * torch.log((r_max / R_src).clamp(min=1.0)))
    Rn = torch.where(geo, Rn, R_src)
    thn = th_src + (th_max - th_src).clamp(min=0) * torch.rand(B, generator=gen)
    thn = torch.where(torch.rand(B, generator=gen) < p_th, thn, th_src)
    cs, cn = torch.cos(torch.deg2rad(th_src)), torch.cos(torch.deg2rad(thn))
    kappa = cn / cs.clamp(min=0.2)                                   # projection of chest motion on the path
    rho = (R_src / Rn) ** 2 * kappa                                  # two-way radar law x reflection lobe
    phc = phi - phi.mean(-1, keepdim=True)
    rot = -(kappa[:, None, None] - 1) * phc                          # rescale the dynamic phase excursion
    m = synth_macro(B, T, gen) * (torch.rand(B, generator=gen) < p_mot).float()[:, None]
    rot = rot - (4 * math.pi / LAM) * m[:, None, :]
    Dn = rho[:, None, None] * D * torch.exp(1j * rot)
    # new static multipath profile with similar power
    room = torch.rand(B, generator=gen) < p_room
    P = 8
    tau = torch.rand(B, P, generator=gen) * 80e-9
    a = torch.complex(torch.randn(B, P, generator=gen), torch.randn(B, P, generator=gen)) * torch.exp(-tau / 30e-9)
    kk = torch.arange(K).float() * (52 / K) * 312.5e3
    cn_ = (a[:, None, :] * torch.exp(-2j * math.pi * kk[None, :, None] * tau[:, None, :])).sum(-1)
    cn_ = cn_ / (cn_.abs().pow(2).mean(-1, keepdim=True).sqrt() + EPS) * c.abs().pow(2).mean(-1, keepdim=True).sqrt()
    c_new = torch.where(room[:, None], 0.5 * c + 0.5 * cn_ * torch.exp(1j * 2 * math.pi * torch.rand(B, 1, generator=gen)), c)
    # restore the additive noise power removed by scaling D, plus 0-4 dB extra noise
    extra = 10 ** (extra_db * torch.rand(B, generator=gen) / 10)
    var_add = (sig ** 2) * (extra[:, None] - (rho[:, None] ** 2).clamp(max=1.0))
    std_add = torch.sqrt(var_add.clamp(min=0) / 2)
    n = torch.complex(torch.randn(B, K, T, generator=gen), torch.randn(B, K, T, generator=gen)) * std_add.unsqueeze(-1)
    return (c_new.unsqueeze(-1) + Dn + n).to(torch.complex64)
