"""
roam_sim.py
ROAM-PPG benchmark: real BIDMC physiology rendered through a reflection-geometry Wi-Fi sensing channel under
controlled shifts of range, posture (chest orientation), motion level, room multipath and radio hardware.

The PPG, ECG and impedance-respiration traces are real (BIDMC, PhysioNet). The chest displacement (respiration,
cardiac mechanical pulse, slow drift) is generated from them exactly as in the earlier Radio-PPG benchmarks.
Everything downstream of the chest is simulated:
  * geometry: a co-located transmitter/receiver pair at range R from the chest, chest normal at angle theta to
    the line of sight; the chest echo amplitude follows the two-way radar law (R^-2 in amplitude) and the
    reflection lobe (cos theta), and chest motion along its normal changes the echo path by 2 d cos(theta);
  * posture sets theta and the relative size of respiratory and cardiac displacement;
  * motion level adds radial body motion: transient bursts, slow sway, step-like repositioning and, at the
    heavy level, talking/typing micro-jitter whose band overlaps the cardiac band;
  * the room sets the static multipath profile, wall-bounced copies of the chest echo with drifting phases and
    people walking past (a moving reflector);
  * hardware is either a laboratory software-defined radio (52 subcarriers, uniform 100 Hz sounding, no
    quantisation, high SNR) or a commodity Wi-Fi chipset (30 grouped subcarriers, irregular packet timing with
    bursty loss, 8-bit CSI with per-packet scaling, uncompensated AGC gain steps, sampling-frequency offset,
    lower SNR).
Both hardware types share one sanitisation (conjugate product with a reference subcarrier, removal of the
time-varying phase slope across subcarriers, decimation to 50 Hz); 16 evenly spaced subcarriers are kept.
"""
import numpy as np
import scipy.signal as ss
from radio_sim import FS_RAW, FS_CSI, FS, C0, FC, DF, ACTIVE, SESSION_S, _bp, _shift, detect_rpeaks, ppg_feet  # noqa

K_IN = 16
LAM = C0 / FC                        # 57.3 mm
COTS_IDX = np.round(np.linspace(0, len(ACTIVE) - 1, 30)).astype(int)    # 30 grouped subcarriers

POSTURE = {"facing": dict(theta=0.0, resp=1.0, card=1.0),
           "oblique": dict(theta=45.0, resp=1.0, card=1.0),
           "supine": dict(theta=60.0, resp=1.3, card=0.8)}

DOMAINS = {
    "Lab":   dict(R=1.0, posture="facing", motion="still", hw="sdr"),
    "R2":    dict(R=2.0, posture="facing", motion="still", hw="sdr"),
    "R3":    dict(R=3.0, posture="facing", motion="still", hw="sdr"),
    "Obl":   dict(R=1.0, posture="oblique", motion="still", hw="sdr"),
    "Sup":   dict(R=1.0, posture="supine", motion="still", hw="sdr"),
    "Light": dict(R=1.0, posture="facing", motion="light", hw="sdr"),
    "Heavy": dict(R=1.0, posture="facing", motion="heavy", hw="sdr"),
    "COTS":  dict(R=1.0, posture="facing", motion="still", hw="cots"),
    "Ward":  dict(R=2.0, posture="supine", motion="light", hw="cots"),
    "Home":  dict(R=2.0, posture="oblique", motion="heavy", hw="cots"),
}
DOM_ID = {d: i for i, d in enumerate(DOMAINS)}
ROOMS = {"office": dict(P=(6, 11), spread=25e-9, walk=0.5),
         "ward": dict(P=(8, 15), spread=35e-9, walk=1.0),
         "home": dict(P=(4, 9), spread=20e-9, walk=0.7)}


def physiology(ppg, ecg, resp, sid):
    """Chest-displacement components at 100 Hz and the 50-Hz reference PPG (as in the earlier benchmarks)."""
    rng = np.random.default_rng(1000 + sid)
    n_raw = len(ppg)
    dur = n_raw / FS_RAW
    rp = detect_rpeaks(ecg) / FS_RAW
    ppg_f = _bp(ppg, 0.5, 8.0, FS_RAW)
    feet, _ = ppg_feet(ppg_f, FS_RAW)
    rr = np.diff(rp)
    rr_mean = np.median(rr) if len(rr) else 0.8
    pep_s = rng.uniform(0.06, 0.12)
    rr_b = np.r_[rr, rr_mean]
    onset = rp + pep_s * (1 + 0.15 * (rr_b / rr_mean - 1)) + rng.normal(0, 0.004, len(rp))
    t = np.arange(int(dur * FS_CSI)) / FS_CSI
    rs = np.interp(t, np.arange(n_raw) / FS_RAW, _bp(resp, 0.05, 1.0, FS_RAW))
    lo, hi = np.percentile(rs, [5, 95])
    d_resp = rng.uniform(3e-3, 7e-3) * (rs - np.median(rs)) / max(hi - lo, 1e-9)
    th = rng.uniform(0.045, 0.065)
    th2 = th * rng.uniform(1.2, 1.5)
    rec_amp = rng.uniform(0.2, 0.45)

    def bump(u, s):
        u = np.clip(u, 0, None)
        return (u / s) ** 2 * np.exp(-u / s) / (4 * np.exp(-2))

    a_c = rng.uniform(0.15e-3, 0.4e-3)
    d_card = np.zeros_like(t)
    for o in onset:
        i0, i1 = int(o * FS_CSI), min(len(t), int((o + 1.2) * FS_CSI))
        if i0 >= len(t) or i1 <= 0:
            continue
        u = t[max(i0, 0):i1] - o
        d_card[max(i0, 0):i1] += a_c * (1 + 0.1 * rng.normal()) * (bump(u, th) - rec_amp * bump(u - 0.25, th2))
    drift = np.cumsum(rng.normal(0, 1, len(t)))
    drift = ss.filtfilt(*ss.butter(2, 0.03 / (FS_CSI / 2)), drift)
    drift = 0.8e-3 * drift / (np.std(drift) + 1e-12)
    n50 = len(t) // 2
    y = ss.resample_poly(ppg_f, 2, 5)[:n50]
    offs = rng.uniform(-1, 1, 2) * 0.04
    half = int(SESSION_S * FS)
    y = np.r_[_shift(y, FS, offs[0])[:half], _shift(y, FS, offs[1])[half:]]
    rr_resp = rs
    return dict(t=t, d_resp=d_resp, d_card=d_card, drift=drift, y=y.astype(np.float32),
                onset=onset.astype(np.float32), rpeak=rp.astype(np.float32), feet=feet.astype(np.float32),
                resp_ref=ss.resample_poly(rr_resp, 1, 2)[:n50].astype(np.float32))


def _slow(rng, n, fs, fc, std):
    x = rng.normal(0, 1, n + 400)
    x = ss.filtfilt(*ss.butter(2, fc / (fs / 2)), x)[200:200 + n]
    return std * x / (np.std(x) + 1e-12)


def _band(rng, n, lo, hi, fs):
    x = _bp(rng.normal(0, 1, n + 128), lo, hi, fs)[64:64 + n]
    return x / (np.std(x) + 1e-12)


def macro_motion(rng, n, level, fs=FS_CSI):
    """Radial body motion (metres) and an aspect-change amplitude modulation for one motion level."""
    dur = n / fs
    m = np.zeros(n)
    am = np.zeros(n)
    spec = {"still": dict(tr=0.3, tr_amp=(1e-3, 3e-3), sway=0.0, step=0.0, talk=0.0),
            "light": dict(tr=2.0, tr_amp=(2e-3, 8e-3), sway=1.5e-3, step=0.0, talk=0.0),
            "heavy": dict(tr=3.0, tr_amp=(5e-3, 15e-3), sway=3e-3, step=2.0, talk=0.5)}[level]
    for _ in range(rng.poisson(spec["tr"] * dur / 60)):
        c, L = rng.uniform(0, dur), rng.uniform(1.0, 3.0)
        i0, i1 = int(c * fs), min(n, int((c + L) * fs))
        if i1 - i0 < 10:
            continue
        w = np.hanning(i1 - i0)
        m[i0:i1] += rng.uniform(*spec["tr_amp"]) * _band(rng, i1 - i0, 0.5, 3.0, fs) * w
        am[i0:i1] += rng.uniform(0.1, 0.4) * w
    if spec["sway"] > 0:
        m += _slow(rng, n, fs, 0.25, spec["sway"])
    for _ in range(rng.poisson(spec["step"] * dur / 60)):
        c, L = rng.uniform(0, dur), rng.uniform(1.0, 2.0)
        i0, i1 = int(c * fs), min(n, int((c + L) * fs))
        if i1 - i0 < 10:
            continue
        shift = rng.choice([-1, 1]) * rng.uniform(5e-3, 25e-3)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, i1 - i0))
        m[i0:i1] += shift * ramp
        m[i1:] += shift
        w = np.hanning(i1 - i0)
        m[i0:i1] += rng.uniform(2e-3, 6e-3) * _band(rng, i1 - i0, 0.5, 3.0, fs) * w
        am[i0:i1] += rng.uniform(0.2, 0.5) * w
    talk = np.zeros(n, bool)
    if spec["talk"] > 0:
        s = 0.0
        while s < dur:
            L = rng.uniform(5, 20)
            if rng.random() < spec["talk"]:
                talk[int(s * fs):min(n, int((s + L) * fs))] = True
            s += L
        jit = rng.uniform(0.1e-3, 0.25e-3) * _band(rng, n, 1.0, 5.0, fs)
        env = ss.filtfilt(*ss.butter(2, 1.0 / (fs / 2)), talk.astype(float))
        m += jit * np.clip(env, 0, 1)
    return m, am, talk


def render(phys, sid, dom, inst=0, off=()):
    """Render one 8-min record of subject `sid` in domain `dom`; returns sanitised 50-Hz CSI ratio (16 subcarriers)."""
    cfg = DOMAINS[dom]
    key = 100003 * sid + 1009 * DOM_ID[dom] + 17 * inst
    rng = np.random.default_rng(key)
    rng_m = np.random.default_rng(key + 7)
    rng_n = np.random.default_rng(key + 11)
    t = phys["t"]
    n = len(t)
    dur = n / FS_CSI
    pos = POSTURE[cfg["posture"]]
    theta = np.deg2rad(max(0.0, pos["theta"] + rng.uniform(-8, 8)))
    R = cfg["R"] * (1 + rng.uniform(-0.08, 0.08))
    d_chest = pos["resp"] * phys["d_resp"] + pos["card"] * phys["d_card"] + phys["drift"]
    m, am, talk = macro_motion(rng_m, n, cfg["motion"])
    path = 2 * np.cos(theta) * d_chest + 2 * m                     # echo path-length change (m)
    room = rng.choice(list(ROOMS))
    rc = ROOMS[room]
    fk = FC + ACTIVE * DF
    NA = 2                                                         # two receive antennas, lambda/2 apart

    def steer(aoa):                                                # (NA,) phase factors for an angle of arrival
        return np.exp(-1j * np.pi * np.sin(aoa) * np.arange(NA))

    # static multipath (leakage + room), one profile per antenna through the angles of arrival
    P = rng.integers(*rc["P"])
    tau_p = np.r_[2e-9, 4e-9 + rng.exponential(rc["spread"], P - 1)]
    pw = np.exp(-(tau_p - tau_p.min()) / rc["spread"])
    a_p = np.sqrt(pw / 2) * (rng.normal(size=P) + 1j * rng.normal(size=P))
    a_p[0] *= 1.5
    aoa_p = rng.uniform(-np.pi / 2, np.pi / 2, P)
    sv = np.stack([steer(x) for x in aoa_p], 1)                                                    # (NA,P)
    H_static = ((a_p[None, :] * sv)[:, None, :] * np.exp(-2j * np.pi * fk[:, None] * tau_p[None, :])[None]).sum(-1)  # (NA,K)
    s_rms = np.sqrt(np.mean(np.abs(H_static) ** 2))
    # chest echo with wall-bounced copies (drifting phases), each with its own angle of arrival
    alpha = rng.uniform(0.3, 0.6) * s_rms * (1.0 / R) ** 2 * np.cos(theta)
    L = rng.integers(2, 4)
    tau_e = np.r_[0.0, rng.uniform(20e-9, 90e-9, L)]
    amp_e = np.r_[1.0, rng.uniform(0.5, 0.95, L)]
    aoa_e = np.r_[rng.uniform(-0.5, 0.5), rng.uniform(-np.pi / 2, np.pi / 2, L)]
    ph_e = np.stack([np.zeros(n)] + [rng.uniform(0, 2 * np.pi) + _slow(rng, n, FS_CSI, 1 / 30, 1.6) for _ in range(L)])
    tau0 = 2 * R / C0
    mod = alpha * (1 + am)[None, :] * np.exp(-2j * np.pi * fk[:, None] * (tau0 + path[None, :] / C0))   # (K,T)
    H = np.empty((NA, len(fk), n), complex)
    g0 = None
    for a in range(NA):
        G = (amp_e[:, None, None] * np.exp(1j * ph_e[:, None, :]) * np.exp(-1j * np.pi * np.sin(aoa_e) * a)[:, None, None]
             * np.exp(-2j * np.pi * fk[None, :, None] * tau_e[:, None, None])).sum(0)
        if g0 is None:
            g0 = np.sqrt(np.mean(np.abs(G) ** 2) + 1e-30)
        H[a] = H_static[a][:, None] + (G / g0) * mod
    # people walking past (moving reflectors)
    n_walk = rng.poisson(rc["walk"] * dur / 60)
    walk_mask = np.zeros(n, bool)
    for _ in range(n_walk):
        c, Lw = rng.uniform(0, dur), rng.uniform(4, 10)
        i0, i1 = int(c * FS_CSI), min(n, int((c + Lw) * FS_CSI))
        if i1 - i0 < 20:
            continue
        v = rng.uniform(0.5, 1.2) * rng.choice([-1, 1])
        rr = rng.uniform(2.0, 5.0) + v * (t[i0:i1] - t[i0])
        aw = rng.uniform(0.1, 0.3) * s_rms * np.hanning(i1 - i0) * (2.0 / np.maximum(rr, 1.0)) ** 2
        aoa_w = rng.uniform(-np.pi / 2, np.pi / 2)
        for a in range(NA):
            H[a, :, i0:i1] += (aw[None, :] * np.exp(-2j * np.pi * fk[:, None] * (2 * rr[None, :] / C0))
                               * np.exp(-1j * np.pi * np.sin(aoa_w) * a))
        walk_mask[i0:i1] = True
    hw = cfg["hw"]
    # impairments common to both receive chains (shared oscillator): cancel in the antenna ratio
    phi = 2 * np.pi * rng.uniform(-2, 2) * t + np.cumsum(rng.normal(0, 0.02, n))
    gain = np.exp(ss.filtfilt(*ss.butter(2, 0.1 / (FS_CSI / 2)), rng.normal(0, 0.3, n)))
    if hw == "sdr":
        sub = np.arange(len(ACTIVE))
        eps = rng.normal(0, 1e-9, n)
        H = (gain * np.exp(1j * phi))[None, None, :] * np.exp(-2j * np.pi * ACTIVE[:, None] * DF * eps[None, :])[None] * H
        snr = rng.uniform(32, 36)
        sn = np.sqrt(np.mean(np.abs(H) ** 2) / 10 ** (snr / 10) / 2)
        Hr = H + sn * (rng_n.normal(size=H.shape) + 1j * rng_n.normal(size=H.shape))
        loss_frac = 0.0
    else:
        sub = COTS_IDX
        Hs = H[:, sub]
        gaps = 1.0 / FS_CSI * rng.gamma(4.0, 0.25, int(dur * FS_CSI * 1.3))
        tp = np.cumsum(gaps)
        tp = tp[tp < t[-1]]
        keep = np.ones(len(tp), bool)
        bad = False
        u1, u2 = rng.random(len(tp)), rng.random(len(tp))
        for i in range(len(tp)):
            if not bad and u1[i] < 0.01:
                bad = True
            elif bad and u1[i] < 0.2:
                bad = False
            if bad and u2[i] < 0.8:
                keep[i] = False
        if "loss" in off:
            keep[:] = True
        if "timing" in off:
            tp = t[:-1] + 0.0
            keep = np.ones(len(tp), bool)
        tp = tp[keep]
        loss_frac = 1 - keep.mean()
        npk = len(tp)
        Hp = np.stack([np.stack([np.interp(tp, t, h.real) + 1j * np.interp(tp, t, h.imag) for h in Ha]) for Ha in Hs])
        common = (np.interp(tp, t, gain) * np.exp(1j * (np.interp(tp, t, phi) + rng.uniform(-np.pi, np.pi, npk))))
        eps = rng.normal(0, 4e-9, npk)
        Hp = common[None, None, :] * np.exp(-2j * np.pi * ACTIVE[sub][:, None] * DF * eps[None, :])[None] * Hp
        # per-chain AGC: uncompensated gain steps with a frequency ripple, partly shared between chains
        n_step = rng.poisson(dur / 8)
        gk = np.zeros((NA, len(sub), npk))
        for _ in range(n_step):
            i0 = rng.integers(0, npk)
            st = rng.uniform(1, 4) * rng.choice([-1, 1])
            for a in range(NA):
                sa = st * (1.0 if a == 0 else rng.uniform(0.4, 1.0))
                rip = 1 + 0.3 * rng.uniform(-1, 1) * np.cos(2 * np.pi * np.arange(len(sub)) / len(sub) * rng.uniform(0.5, 2)
                                                           + rng.uniform(0, 2 * np.pi))
                gk[a, :, i0:] += (sa * rip)[:, None]
        gk = gk - np.median(gk, axis=2, keepdims=True)
        if "agc" not in off:
            Hp = 10 ** (gk / 20) * Hp
        snr = rng.uniform(28, 32) if "snr" not in off else rng.uniform(32, 36)
        sn = np.sqrt(np.mean(np.abs(Hp) ** 2) / 10 ** (snr / 10) / 2)
        Hp = Hp + sn * (rng_n.normal(size=Hp.shape) + 1j * rng_n.normal(size=Hp.shape))
        # 8-bit CSI with per-packet, per-chain scaling
        sc = np.maximum(np.abs(Hp.real).max(1), np.abs(Hp.imag).max(1))[:, None, :] / 127.0
        if "quant" not in off:
            Hp = (np.round(Hp.real / sc) + 1j * np.round(Hp.imag / sc)) * sc
        Hr = np.stack([np.stack([np.interp(t, tp, h.real) + 1j * np.interp(t, tp, h.imag) for h in Ha]) for Ha in Hp])
    # ---------- shared sanitisation: CSI ratio between the two receive antennas ----------
    # cancels the common phase, CFO/SFO and common gain, and maps the circular trajectory of the chest echo to
    # another circle (Moebius transform); per-chain AGC steps and quantisation survive
    Q = Hr[0] / (Hr[1] + 1e-9 * np.mean(np.abs(Hr[1])))
    sel = np.round(np.linspace(0, len(sub) - 1, K_IN)).astype(int)
    Qs = Q[sel]
    Qd = ss.decimate(Qs.real, 2, axis=1, zero_phase=True) + 1j * ss.decimate(Qs.imag, 2, axis=1, zero_phase=True)
    n50 = Qd.shape[1]
    return dict(Q=Qd.astype(np.complex64), R=np.float32(R), theta=np.float32(np.rad2deg(theta)),
                room=room, snr=np.float32(snr), loss=np.float32(loss_frac),
                macro=ss.decimate(m, 2, zero_phase=True)[:n50].astype(np.float32),
                talk=talk[::2][:n50], walk=walk_mask[::2][:n50],
                alpha_rel=np.float32(alpha / s_rms))
