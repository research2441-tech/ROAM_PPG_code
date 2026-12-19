"""
roam_analyse.py
Window metrics for every protocol, method, adaptation mode, fold, subject, domain and session; subject-level
aggregation; paired Wilcoxon signed-rank tests with Holm correction; respiration-lock diagnostics; a model-free
heart-rate reference; motion-intensity and range breakdowns. Writes results/roam_windows.csv.gz and
results/roam_results.json.
"""
import os
import json
import glob
import numpy as np
import pandas as pd
import scipy.signal as ss
from scipy.stats import wilcoxon, rankdata
from multiprocessing import Pool
import torch
import roam_front as fe
import roam_train as rt
from roam_metrics import window_metrics

RUNS = rt.OUT
CACHE = rt.CACHE
RES = os.path.join(os.environ.get("CS_WORKDIR", "."), "results")
FS = 50


def _resp_ref(sid):
    r = np.load(os.path.join(CACHE, f"phys{sid:02d}.npz"))["resp_ref"]
    return r


def dom_freq(x, lo, hi):
    f, p = ss.welch(x - x.mean(), FS, nperseg=min(len(x), 400), nfft=4096)
    m = (f >= lo) & (f <= hi)
    return f[m][np.argmax(p[m])]


def one_file(fn):
    base = os.path.basename(fn)[:-4]
    proto, rest = (base.split("_", 1) if not base.startswith("LOCO") else ("_".join(base.split("_")[:2]), "_".join(base.split("_")[2:])))
    method, fold = rest.rsplit("_f", 1)
    D = np.load(fn)
    rows = []
    resp_cache = {}
    for key in D.files:
        if not key.startswith("p_"):
            continue
        parts = key.split("_")
        # p_<mode>_<sid>_<dom>_<ses>; mode may contain an underscore
        ses, dom, sid = int(parts[-1]), parts[-2], int(parts[-3])
        mode = "_".join(parts[1:-3])
        P = D[key].astype(np.float32)
        Y = D[f"y_{sid}_{dom}_{ses}"].astype(np.float32)
        A = D[f"a_{sid}_{dom}_{ses}"]
        if sid not in resp_cache:
            resp_cache[sid] = _resp_ref(sid)
        rr = resp_cache[sid]
        for w in range(len(P)):
            m = window_metrics(P[w], Y[w])
            fo = dom_freq(P[w], 0.7, 3.5)
            fh = dom_freq(Y[w], 0.7, 3.5)
            seg = rr[A[w]:A[w] + 400]
            fr = dom_freq(seg, 0.1, 0.7)
            harm = np.abs(fo - fr * np.arange(1, 6)).min()
            m.update(proto=proto, method=method, mode=mode, fold=int(fold), sid=sid, dom=dom, ses=ses, win=w,
                     resp_lock=bool(harm < 0.04 and abs(fo - fh) > 0.1), f_out=fo, f_hr=fh, f_resp=fr)
            rows.append(m)
    return rows


def model_free():
    """Spectral heart rate taken directly from the combined micro-displacement channel (no learning)."""
    rows = []
    F_ = rt.folds()
    for sid in sorted(s for f in F_ for s in f):
        for dom in rt.ALL:
            for ses, (Qw, Y, a) in enumerate(rt.test_windows(sid, dom)):
                with torch.no_grad():
                    x = fe.msf_input(Qw)
                mic = x[:, :16].mean(1).numpy()[:, 96:]
                for w in range(len(mic)):
                    fo = dom_freq(mic[w], 0.6, 3.0)
                    fh = dom_freq(Y[w], 0.6, 3.0)
                    rows.append(dict(sid=sid, dom=dom, ses=ses, win=w, hr_err=abs(fo - fh) * 60, usable_hr=abs(fo - fh) * 60 <= 5))
    return pd.DataFrame(rows)


def window_context():
    """Per-window radial motion speed (simulation ground truth), talking and walking flags, nominal SNR."""
    rows = []
    F_ = rt.folds()
    for sid in sorted(s for f in F_ for s in f):
        for dom in rt.ALL:
            D = np.load(os.path.join(CACHE, f"s{sid:02d}_{dom}.npz"), allow_pickle=True)
            mac = D["macro"]
            for ses in range(2):
                for w, st in enumerate(np.arange(rt.CTX, rt.SESSION - rt.T_OUT + 1, rt.T_OUT)):
                    a = ses * rt.SESSION + st
                    seg = mac[a:a + 400]
                    rows.append(dict(sid=sid, dom=dom, ses=ses, win=w, speed=float(np.mean(np.abs(np.diff(seg))) * FS * 1000),
                                     talk=bool(D["talk"][a:a + 400].mean() > 0.3), walk=bool(D["walk"][a:a + 400].mean() > 0.3),
                                     snr=float(D["snr"]), R=float(D["R"]), theta=float(D["theta"]), room=str(D["room"]),
                                     loss=float(D["loss"])))
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def paired(a, b):
    """Wilcoxon signed-rank (two-sided) and rank-biserial effect size; a, b subject-level, a - b > 0 favours a."""
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if len(nz) < 5:
        return np.nan, np.nan, int((d > 0).sum()), len(d)
    p = wilcoxon(nz).pvalue
    r = rankdata(np.abs(nz))
    rb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()
    return p, rb, int((d > 0).sum()), len(d)


def main():
    os.makedirs(RES, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RUNS, "*.npz")))
    with Pool(2) as pool:
        rows = [r for rs in pool.map(one_file, files) for r in rs]
    W = pd.DataFrame(rows)
    C = window_context()
    W = W.merge(C, on=["sid", "dom", "ses", "win"], how="left")
    W.to_csv(os.path.join(RES, "roam_windows.csv.gz"), index=False)
    MF = model_free()
    MF.to_csv(os.path.join(RES, "roam_modelfree.csv.gz"), index=False)
    print("windows", len(W))


if __name__ == "__main__":
    main()
