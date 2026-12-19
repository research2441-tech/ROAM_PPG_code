"""
roam_metrics.py
Window-level fidelity and usability metrics. The reference is the recorded finger PPG of the same 8-s window.
  r          Pearson correlation of the synthesised and reference waveforms
  hr_err     |spectral heart rate (synthesised) - spectral heart rate (reference)|, bpm (Welch, 0.6-3 Hz)
  usable_hr  hr_err <= 5 bpm
  usable_ibi systolic peaks matched within 150 ms with sensitivity and precision >= 0.8, at least three
             matched inter-beat intervals and median |IBI error| <= 50 ms
"""
import numpy as np
import scipy.signal as ss
from radio_sim import ppg_feet

FS = 50


def spectral_hr(x, fs=FS):
    f, p = ss.welch(x - x.mean(), fs, nperseg=min(len(x), 400), nfft=4096)
    m = (f >= 0.6) & (f <= 3.0)
    return 60 * f[m][np.argmax(p[m])]


def ibi_stats(yh, y, tol=0.15):
    _, pe = ppg_feet(yh.astype(float), FS)
    _, pr = ppg_feet(y.astype(float), FS)
    if len(pr) < 3:
        return np.nan, np.nan, np.nan, 0
    match = np.full(len(pr), np.nan)
    used = set()
    for i, t in enumerate(pr):
        if len(pe) == 0:
            break
        j = int(np.argmin(np.abs(pe - t)))
        if abs(pe[j] - t) <= tol and j not in used:
            match[i] = pe[j]
            used.add(j)
    sens = np.mean(np.isfinite(match))
    ppv = len(used) / len(pe) if len(pe) else 0.0
    ok = np.isfinite(match[1:]) & np.isfinite(match[:-1])
    err = np.abs(np.diff(match)[ok] - np.diff(pr)[ok])
    return sens, ppv, (np.median(err) * 1000 if len(err) else np.nan), int(ok.sum())


def window_metrics(yh, y):
    yh = np.asarray(yh, float)
    y = np.asarray(y, float)
    r = np.corrcoef(yh, y)[0, 1] if yh.std() > 1e-8 else 0.0
    yz = (yh - yh.mean()) / (yh.std() + 1e-8)
    mse = np.mean((yz - y) ** 2)
    he = abs(spectral_hr(yh) - spectral_hr(y))
    sens, ppv, ibi, n = ibi_stats(yh, y)
    u_ibi = bool(n >= 3 and sens >= 0.8 and ppv >= 0.8 and ibi <= 50)
    return dict(r=r, mse=mse, hr_err=he, usable_hr=he <= 5.0, usable_ibi=u_ibi, sens=sens, ppv=ppv, ibi_err=ibi)
