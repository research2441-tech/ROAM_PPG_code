"""
roam_train.py
Protocols, training and test-time evaluation for ROAM-PPG and the compared methods.

Protocols (all subject-disjoint, three folds):
  LAB     train on the laboratory domain only (1 m, facing, still, SDR); test on all ten domains
  LOCO_R  leave the 3-m range out            LOCO_P  leave the supine posture out
  LOCO_M  leave heavy motion out             LOCO_H  leave the commodity chipset out
  MD      train on all eight single-shift domains; test on all ten (the compound Ward and Home domains are
          held out; the single-shift domains give the in-domain reference for each LOCO hold-out)
Methods (one network recipe; only input, augmentation and feature mixing differ):
  erm_csi   Radio-PPG style CSI input, empirical risk minimisation
  mix_csi   CSI input with MixStyle (domain-generalisation baseline)
  erm_msf   motion-separation front end, no geometry augmentation
  rga_csi   CSI input with reflection-geometry augmentation
  roam      motion-separation front end + reflection-geometry augmentation (ROAM-PPG before adaptation)
  roam_in   as roam, with augmented ranges capped at 2 m (no extrapolation beyond the training ranges)
Test-time adaptation (episodic, per 4-min unlabelled session, normalisation layers only):
  none, bn (statistics only), tent_wide (spectral entropy 0.1-4 Hz), tent_card (0.7-3.5 Hz),
  roam_tta (cardiac-band entropy + respiration-band penalty + periodicity-consistency safeguard)

Usage: python roam_train.py <fold> [protocol ...]   (writes $CS_WORKDIR/.cache/roam_runs/<proto>_<method>_f<k>.npz)
"""
import os
import sys
import time
import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
import roam_sim as sim
import roam_front as fe
from roam_models import SynthNet, bn_params

torch.set_num_threads(int(os.environ.get("ROAM_THREADS", "2")))
CACHE = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "roam")
OUT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "roam_runs")
FS, CTX, T_OUT = 50, 96, 400
T_IN = CTX + T_OUT
SESSION = 12000
EXCLUDE = {3}
SINGLE = ["Lab", "R2", "R3", "Obl", "Sup", "Light", "Heavy", "COTS"]
ALL = SINGLE + ["Ward", "Home"]
PROTOCOLS = {
    "LAB": (["Lab"], ALL),
    "LOCO_R": ([d for d in SINGLE if d != "R3"], ["R3"]),
    "LOCO_P": ([d for d in SINGLE if d != "Sup"], ["Sup"]),
    "LOCO_M": ([d for d in SINGLE if d != "Heavy"], ["Heavy"]),
    "LOCO_H": ([d for d in SINGLE if d != "COTS"], ["COTS"]),
    "MD": (SINGLE, ALL),
}
METHODS = {
    "erm_csi": dict(front="csi", rga=False, mix=False),
    "mix_csi": dict(front="csi", rga=False, mix=True),
    "erm_msf": dict(front="msf", rga=False, mix=False),
    "rga_csi": dict(front="csi", rga=True, mix=False),
    "roam": dict(front="msf", rga=True, mix=False),
    "roam_in": dict(front="msf", rga=True, mix=False, r_max=2.0),
    "erm_phase": dict(front="phase", rga=False, mix=False),
}
CIN = {"csi": 2 * sim.K_IN, "msf": 2 * sim.K_IN + 2, "phase": sim.K_IN + 2}
TTA_FOR = {"erm_csi", "roam"}
TTA_MODES = ["none", "bn", "bn_mix", "tent_wide", "tent_card", "roam_tta"]
STEPS = int(os.environ.get("ROAM_STEPS", "600"))
BS = 32


def folds(n=3, seed=11):
    sids = np.array([s for s in range(1, 54) if s not in EXCLUDE])
    perm = np.random.default_rng(seed).permutation(sids)
    return [sorted(perm[i::n].tolist()) for i in range(n)]


def nominal(dom):
    c = sim.DOMAINS[dom]
    return c["R"], sim.POSTURE[c["posture"]]["theta"]


def zs(y):
    return (y - y.mean(-1, keepdims=True)) / (y.std(-1, keepdims=True) + 1e-6)


class Pool:
    """All 8-min records of a set of subjects and domains, with nominal geometry per record."""
    def __init__(self, sids, doms):
        self.Q, self.Y, self.geo, self.keys = [], [], [], []
        for s in sids:
            y = np.load(os.path.join(CACHE, f"phys{s:02d}.npz"))["y"]
            for d in doms:
                self.Q.append(np.load(os.path.join(CACHE, f"s{s:02d}_{d}.npz"))["Q"])
                self.Y.append(y)
                self.geo.append(nominal(d))
                self.keys.append((s, d))

    def sample(self, rng, B):
        X, Y, R, T = [], [], [], []
        for _ in range(B):
            i = rng.integers(len(self.Q))
            ses = rng.integers(2)
            st = rng.integers(CTX, SESSION - T_OUT + 1)
            a = ses * SESSION + st
            X.append(self.Q[i][:, a - CTX:a + T_OUT])
            Y.append(self.Y[i][a:a + T_OUT])
            R.append(self.geo[i][0]); T.append(self.geo[i][1])
        return (torch.from_numpy(np.stack(X)), torch.from_numpy(zs(np.stack(Y)).astype(np.float32)),
                torch.tensor(R, dtype=torch.float32), torch.tensor(T, dtype=torch.float32))


def test_windows(sid, dom):
    Q = np.load(os.path.join(CACHE, f"s{sid:02d}_{dom}.npz"))["Q"]
    y = np.load(os.path.join(CACHE, f"phys{sid:02d}.npz"))["y"]
    out = []
    for ses in range(2):
        st = np.arange(CTX, SESSION - T_OUT + 1, T_OUT)
        a = ses * SESSION + st
        X = np.stack([Q[:, b - CTX:b + T_OUT] for b in a])
        Y = zs(np.stack([y[b:b + T_OUT] for b in a])).astype(np.float32)
        out.append((torch.from_numpy(X), Y, a))
    return out


def features(Q, front):
    """csi: detrended CSI ratio; msf: motion-separation front end (micro CSI residual + macro channels);
    phase: phase-domain micro channels + macro channels (ablation)."""
    if front == "csi":
        return fe.csi_input(Q)
    if front == "msf":
        return fe.csi_macro(Q)
    return fe.msf_input(Q)


def light_aug(Q, gen):
    B = Q.shape[0]
    rot = torch.exp(1j * 2 * math.pi * torch.rand(B, 1, 1, generator=gen))
    sc = 0.8 + 0.45 * torch.rand(B, 1, 1, generator=gen)
    return (Q * rot * sc).to(torch.complex64)


def train(method, train_sids, train_doms, seed, log):
    cfg = METHODS[method]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    pool = Pool(train_sids, train_doms)
    net = SynthNet(CIN[cfg["front"]], mixstyle=cfg["mix"])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS, pct_start=0.1)
    net.train()
    t0, run = time.time(), 0.0
    for it in range(STEPS):
        Q, Y, R, T = pool.sample(rng, BS)
        Q = light_aug(Q, gen)
        if cfg["rga"]:
            Q = fe.rga(Q, R, T, gen, r_max=cfg.get("r_max", 3.5))
        x = features(Q, cfg["front"])
        loss = F.mse_loss(net(x), Y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if it else loss.item()
        if (it + 1) % 300 == 0:
            log(f"  {method} step {it + 1} loss {run:.3f} ({time.time() - t0:.0f}s)")
    net.eval()
    return net


# ---------------------------------------------------------------- test-time adaptation
FREQ = torch.fft.rfftfreq(2048, 1 / FS)


def spectrum(yh):
    w = torch.hann_window(yh.shape[-1])
    return torch.fft.rfft((yh - yh.mean(-1, keepdim=True)) * w, n=2048).abs() ** 2


def band_entropy(P, lo, hi):
    m = (FREQ >= lo) & (FREQ <= hi)
    p = P[:, m] / (P[:, m].sum(-1, keepdim=True) + 1e-12)
    return -(p * torch.log(p + 1e-12)).sum(-1)


def dom_freq(P, lo=0.7, hi=3.5):
    m = (FREQ >= lo) & (FREQ <= hi)
    return FREQ[m][P[:, m].argmax(-1)]


def resp_rate(Q):
    """Model-free respiration rate per window from the macro-motion channel of the front end."""
    with torch.no_grad():
        _, parts = fe.msf_input(Q, return_parts=True)
        mac = parts["mac"][:, 0]
        P = spectrum(mac)
        m = (FREQ >= 0.1) & (FREQ <= 0.7)
        return FREQ[m][P[:, m].argmax(-1)]


def resp_locked(f, fr, tol=0.04):
    k = torch.arange(1, 6).float()
    return (torch.abs(f[:, None] - k[None, :] * fr[:, None]) < tol).any(-1)


def set_bn_batchstats(net):
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.train()
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None


BETA = float(os.environ.get("ROAM_BETA", "0.1"))


def mix_bn_stats(net, x, beta):
    """Replace every BN layer's running statistics by (1-beta)*source + beta*session statistics (eval mode after)."""
    src = {}
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            src[m] = (m.running_mean.clone(), m.running_var.clone())
            m.reset_running_stats()
            m.momentum = None                       # cumulative average over the session
            m.train()
    with torch.no_grad():
        net(x)
    for m, (mu, var) in src.items():
        m.running_mean.mul_(beta).add_((1 - beta) * mu)
        m.running_var.mul_(beta).add_((1 - beta) * var)
        m.momentum = 0.1
        m.eval()


def adapt(src, x, Q, mode, steps=6, lr=5e-3, beta=None):
    """Episodic adaptation on one unlabelled session; returns predictions (n_win, 400) and a diagnostic dict.
    bn: session statistics only (beta = 1); entropy-based modes use statistics mixed with the source ones
    (weight beta on the session) and then update the BN affine parameters."""
    beta = BETA if beta is None else beta
    if mode == "none":
        with torch.no_grad():
            return src(x).numpy(), {}
    net = copy.deepcopy(src)
    net.eval()
    if mode == "bn":
        mix_bn_stats(net, x, 1.0)
        with torch.no_grad():
            return net(x).numpy(), {}
    mix_bn_stats(net, x, beta)
    if mode == "bn_mix":
        with torch.no_grad():
            return net(x).numpy(), {}
    for p in net.parameters():
        p.requires_grad_(False)
    params = bn_params(net)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    lo, hi = (0.1, 4.0) if mode == "tent_wide" else (0.7, 3.5)
    info = {"stopped": -1}
    if mode == "roam_tta":
        fr = resp_rate(Q)
        with torch.no_grad():
            P0 = spectrum(net(x))
        f0 = dom_freq(P0)
        lock0 = resp_locked(f0, fr)
        good = [p.detach().clone() for p in params]
    for s in range(steps):
        yh = net(x)
        P = spectrum(yh)
        ent = band_entropy(P, lo, hi)
        if mode == "roam_tta":
            with torch.no_grad():
                ft = dom_freq(P)
                lock = resp_locked(ft, fr) & ~lock0
                drift = (torch.abs(ft - f0) > 0.15).float().mean().item()
                if s > 0 and (lock.float().mean().item() - 0.0 > 0.1 or drift > 0.3):
                    with torch.no_grad():
                        for p, g in zip(params, good):
                            p.copy_(g)
                    info["stopped"] = s
                    break
                good = [p.detach().clone() for p in params]
            mlow = (FREQ >= 0.05) & (FREQ < 0.7)
            mall = (FREQ >= 0.05) & (FREQ <= 4.0)
            low = P[:, mlow].sum(-1) / (P[:, mall].sum(-1) + 1e-12)
            keep = (~lock).float()
            loss = ((ent + 2.0 * low) * keep).sum() / (keep.sum() + 1e-6)
        else:
            loss = ent.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(x).numpy(), info


def run_protocol(k, proto, methods=None, log=print):
    os.makedirs(OUT, exist_ok=True)
    F_ = folds()
    test_sids = F_[k]
    train_sids = [s for j, f in enumerate(F_) if j != k for s in f]
    tr_doms, te_doms = PROTOCOLS[proto]
    if proto == "MD":
        meths = ["erm_csi", "mix_csi", "roam"]
    else:
        meths = ["erm_csi", "mix_csi", "erm_msf", "rga_csi", "roam"]
        if proto == "LOCO_R":
            meths.append("roam_in")
        if proto in ("LAB", "LOCO_M"):
            meths.append("erm_phase")
    if methods:
        meths = [m for m in meths if m in methods]
    for method in meths:
        fn = os.path.join(OUT, f"{proto}_{method}_f{k}.npz")
        if os.path.exists(fn):
            continue
        log(f"[{proto} f{k}] {method}: train on {len(train_sids)} subjects x {tr_doms}")
        t0 = time.time()
        pt = fn.replace(".npz", ".pt")
        if os.path.exists(pt):
            cfg = METHODS[method]
            net = SynthNet(CIN[cfg["front"]], mixstyle=cfg["mix"])
            net.load_state_dict(torch.load(pt))
            net.eval()
            t_tr = float("nan")
        else:
            net = train(method, train_sids, tr_doms, seed=100 * k + 7, log=log)
            t_tr = time.time() - t0
            torch.save(net.state_dict(), pt)
        # entropy-based adaptation: ROAM model everywhere, CSI baseline in the leave-one-condition-out protocols;
        # in the ten-domain protocols (LAB, MD) the entropy-based modes run on the first session of each subject
        tta = (method == "roam" or (method == "erm_csi" and proto.startswith("LOCO"))) and not os.environ.get("ROAM_NO_TTA")
        res, modes = {}, (TTA_MODES if tta else ["none"])
        stops = {m: [] for m in modes}
        for sid in test_sids:
            for dom in te_doms:
                for ses, (Qw, Y, a) in enumerate(test_windows(sid, dom)):
                    x = features(Qw, METHODS[method]["front"])
                    res[f"y_{sid}_{dom}_{ses}"] = Y.astype(np.float16)
                    res[f"a_{sid}_{dom}_{ses}"] = a.astype(np.int32)
                    for mode in modes:
                        if mode in ("tent_wide", "tent_card", "roam_tta") and proto in ("LAB", "MD") and ses == 1:
                            continue
                        yh, info = adapt(net, x, Qw, mode)
                        res[f"p_{mode}_{sid}_{dom}_{ses}"] = yh.astype(np.float16)
                        if "stopped" in info:
                            stops[mode].append(info["stopped"])
        for mode, v in stops.items():
            if v:
                res[f"stops_{mode}"] = np.array(v, np.int16)
        res["t_train"] = np.float32(t_tr)
        res["t_total"] = np.float32(time.time() - t0)
        np.savez_compressed(fn, **res)
        log(f"[{proto} f{k}] {method} done in {time.time() - t0:.0f}s (train {t_tr:.0f}s)")


if __name__ == "__main__":
    k = int(sys.argv[1])
    protos = sys.argv[2:] or list(PROTOCOLS)
    lf = open(os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", f"roam_log_f{k}.txt"), "a")

    def log(s):
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    only = [m for m in os.environ.get("ROAM_METHODS", "").split(",") if m]
    for p in protos:
        run_protocol(k, p, methods=only or None, log=log)
