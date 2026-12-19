"""
roam_figs.py — result figures for ROAM-PPG (grayscale). Reads results/roam_summary.json, the run files and the
benchmark cache; writes PNG files to the folder given as the first argument.
"""
import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import roam_front as fe
import roam_train as rt
from roam_analyse import RES

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
GR = ["#000000", "#4d4d4d", "#808080", "#b3b3b3", "#d9d9d9", "#f0f0f0", "#ffffff"]
HATCH = ["", "////", "", "....", "xxxx", "\\\\\\\\", "----"]
DOMS = ["Lab", "R2", "R3", "Obl", "Sup", "Light", "Heavy", "COTS", "Ward", "Home"]


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def bars(ax, groups, series, vals, ylabel, ylim=None, legend=True, ncol=3):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = [vals[g].get(s, np.nan) for g in groups]
        ax.bar(x - 0.4 + w / 2 + i * w, v, w * 0.92, color=GR[i % len(GR)], edgecolor="black", linewidth=0.4,
               hatch=HATCH[i % len(HATCH)], label=s)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if legend:
        ax.legend(ncol=ncol, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.22), handlelength=1.6, columnspacing=1.0)


def fig_lab(S, out):
    series = ["ERM-CSI", "ERM-CSI+ROAM-TTA", "MixStyle-CSI", "RGA-CSI", "ROAM-DG", "ROAM-PPG"]
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4))
    v1 = {d: {s: S["lab"][d][s]["uhr"] for s in series if s in S["lab"].get(d, {})} for d in DOMS}
    v2 = {d: {s: S["lab"][d][s]["r"] for s in series if s in S["lab"].get(d, {})} for d in DOMS}
    bars(axs[0], DOMS, series, v1, "Usable HR windows (%)", (0, 100), ncol=6)
    mf = [S["modelfree"].get(d, np.nan) for d in DOMS]
    axs[0].plot(np.arange(len(DOMS)), mf, ls="none", marker="_", ms=14, mew=1.4, color="black", label="Model-free")
    axs[0].text(9.45, mf[-1], "model-free", fontsize=5.6, va="center")
    bars(axs[1], DOMS, series, v2, "Waveform correlation r", (0, 0.8), legend=False)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(out)


def fig_loco(S, out):
    series = ["ERM-CSI", "MixStyle-CSI", "ERM-MSF", "RGA-CSI", "ROAM-DG", "ROAM-PPG", "ERM-CSI+ROAM-TTA"]
    holds = [("LOCO_R", "R3 (range)"), ("LOCO_P", "Sup (posture)"), ("LOCO_M", "Heavy (motion)"), ("LOCO_H", "COTS (hardware)")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, met, lab, ylim in ((axs[0], "uhr", "Usable HR windows (%)", (0, 100)), (axs[1], "uibi", "Usable IBI windows (%)", (0, 60)),
                               (axs[2], "r", "Waveform correlation r", (0, 0.7))):
        vals = {h: {s: S["loco"][p][s][met] for s in series if s in S["loco"].get(p, {})} for p, h in holds}
        bars(ax, [h.split(" ")[0] for _, h in holds], series, {h.split(" ")[0]: vals[h] for _, h in holds}, lab, ylim, legend=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, 1.06), handlelength=1.4, columnspacing=0.8)
    for a, s in zip(axs, "abc"):
        letter(a, s)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out)


def fig_tta(S, out):
    modes = [("ROAM-DG", "None"), ("ROAM-DG+BN", "BN"), ("ROAM-DG+BN-mix", "BN-mix"), ("ROAM-DG+Tent-wide", "Tent-wide"),
             ("ROAM-DG+Tent-card", "Tent-card"), ("ROAM-PPG", "ROAM-TTA")]
    holds = [("LOCO_R", "R3"), ("LOCO_P", "Sup"), ("LOCO_M", "Heavy"), ("LOCO_H", "COTS")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    names = [m[1] for m in modes]
    for ax, met, lab, ylim in ((axs[0], "uhr", "Usable HR windows (%)", (0, 100)), (axs[1], "lock", "Respiration-locked windows (%)", None)):
        vals = {h: {n: S["loco"][p][m][met] for m, n in modes if m in S["loco"].get(p, {})} for p, h in holds}
        bars(ax, [h for _, h in holds], names, vals, lab, ylim, legend=False)
    hh, ll = axs[0].get_legend_handles_labels()
    fig.legend(hh, ll, ncol=6, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout(w_pad=2)
    fig.savefig(out)


def fig_motion(S, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    styles = {"ERM-CSI": ("o", "-", GR[0]), "MixStyle-CSI": ("s", "--", GR[1]), "Phase-MSF": ("^", ":", GR[2]),
              "ROAM-DG": ("D", "-.", GR[2]), "ROAM-PPG": ("v", "-", GR[1]), "ERM-CSI+ROAM-TTA": ("o", "-", GR[0])}
    for lab, (mk, ls, col) in styles.items():
        if lab not in S["motion"]:
            continue
        v = [b["uhr"] for b in S["motion"][lab]]
        ax.plot([0, 1, 2], v, marker=mk, ls=ls, color=col, lw=1.0, ms=4, label=lab, mfc=col if lab in ("ROAM-PPG", "ERM-CSI+ROAM-TTA") else "white")
    e = S["motion_edges"]
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"< {e[0]:.0f}", f"{e[0]:.0f}–{e[1]:.0f}", f"> {e[1]:.0f}"])
    ax.set_xlabel("Radial body speed of the window (mm/s)")
    ax.set_ylabel("Usable HR windows (%)")
    ax.set_xlim(-0.3, 2.3)
    ax.legend(fontsize=6, loc="upper right")
    fig.savefig(out)


def front_validity(dom="Heavy"):
    """Spearman correlation between the macro-speed channel and the true radial speed, per window, all subjects."""
    from scipy.stats import spearmanr
    rows = []
    for sid in sorted(s for f in rt.folds() for s in f):
        D = np.load(os.path.join(rt.CACHE, f"s{sid:02d}_{dom}.npz"), allow_pickle=True)
        q, mac = D["Q"], D["macro"]
        st = np.arange(rt.CTX, rt.SESSION - rt.T_OUT + 1, rt.T_OUT)
        starts = np.r_[st, st + rt.SESSION]
        W = torch.from_numpy(np.stack([q[:, s - 96:s + 400] for s in starts]))
        with torch.no_grad():
            sp = fe.msf_input(W)[:, -1].numpy()
        for i, s in enumerate(starts):
            tv = np.abs(np.gradient(mac[s - 96:s + 400])) * 50 * 1000
            tv = np.convolve(tv, np.ones(25) / 25, mode="same")
            rho = spearmanr(sp[i], tv).correlation if tv.std() > 0 else np.nan
            rows.append((sid, int(s), float(rho), float(np.mean(tv))))
    return rows


def fig_front(out, dom="Heavy"):
    rows = front_validity(dom)
    rho = np.array([r[2] for r in rows])
    med = np.nanmedian(rho)
    j = int(np.nanargmin(np.abs(rho - med)))
    sid, s0 = rows[j][0], rows[j][1]
    Q = np.load(os.path.join(rt.CACHE, f"s{sid:02d}_{dom}.npz"), allow_pickle=True)
    y = np.load(os.path.join(rt.CACHE, f"phys{sid:02d}.npz"))["y"]
    mac_true = Q["macro"]
    q = Q["Q"]
    W = torch.from_numpy(q[:, s0 - 96:s0 + 400][None])
    feats, P = fe.msf_input(W, return_parts=True)
    k = int(P["w"][0].argmax())
    t = np.arange(496) / 50
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
    z = W[0, k].numpy()
    axs[0].plot(z.real, z.imag, color="black", lw=0.5)
    c = P["c"][0, k].numpy()
    r = P["r"][0, k].item()
    th = np.linspace(0, 2 * np.pi, 200)
    axs[0].plot(c.real + r * np.cos(th), c.imag + r * np.sin(th), color="#808080", lw=0.8, ls="--")
    axs[0].plot([c.real], [c.imag], marker="+", color="black", ms=6)
    axs[0].set_aspect("equal", adjustable="datalim")
    axs[0].set_xlabel("Re Q")
    axs[0].set_ylabel("Im Q")
    phi = P["phi"][0, k].numpy()
    axs[1].plot(t, phi - phi.mean(), color="#9a9a9a", lw=0.7, label="phase")
    axs[1].plot(t, P["macro"][0, k].numpy(), color="black", lw=1.0, label="macro")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Dynamic phase (rad)")
    axs[1].legend(fontsize=5.6, loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2)
    spd = feats[0, -1].numpy()
    tm = mac_true[s0 - 96:s0 + 400] * 1000
    tv = np.convolve(np.abs(np.gradient(tm)) * 50, np.ones(25) / 25, mode="same")
    axs[2].plot(t, tv, color="#9a9a9a", lw=0.8)
    ax2 = axs[2].twinx()
    ax2.plot(t, spd, color="black", lw=1.0)
    ax2.set_ylabel("Macro speed channel", fontsize=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    axs[2].set_xlabel("Time (s)")
    axs[2].set_ylabel("True radial speed (mm/s)")
    csi = fe.csi_input(W)[0, k].numpy()
    axs[3].plot(t[96:], (csi[96:] - csi[96:].mean()) / (csi[96:].std() + 1e-9), color="#9a9a9a", lw=0.6, label="CSI residual")
    yy = y[s0:s0 + 400]
    axs[3].plot(t[96:], (yy - yy.mean()) / yy.std(), color="black", lw=0.9, label="finger PPG")
    axs[3].set_xlabel("Time (s)")
    axs[3].set_ylabel("z-score")
    axs[3].legend(fontsize=5.6, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.18))
    for a, s in zip(axs, "abcd"):
        letter(a, s)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out)
    return dict(sid=int(sid), dom=dom, start=int(s0), k=k, rho_window=float(rho[j]), rho_median=float(med),
                rho_iqr=[float(np.nanpercentile(rho, 25)), float(np.nanpercentile(rho, 75))], n=int(np.isfinite(rho).sum()))


def fig_examples(out, picks=(("LOCO_M", "Heavy"), ("LOCO_H", "COTS"), ("LOCO_R", "R3"))):
    fig, axs = plt.subplots(len(picks), 1, figsize=(7.2, 1.25 * len(picks) + 0.3), sharex=True)
    info = []
    for ax, (proto, dom) in zip(axs, picks):
        A = np.load(os.path.join(rt.OUT, f"{proto}_erm_csi_f0.npz"))
        Bf = np.load(os.path.join(rt.OUT, f"{proto}_roam_f0.npz"))
        best = None
        for key in Bf.files:
            if key.startswith("p_roam_tta_") and key.endswith(f"_{dom}_0"):
                sid = key.split("_")[3]
                Y = Bf[f"y_{sid}_{dom}_0"].astype(float)
                P = Bf[key].astype(float)
                Pa = A[f"p_none_{sid}_{dom}_0"].astype(float)
                for w in range(len(Y)):
                    ra = np.corrcoef(P[w], Y[w])[0, 1]
                    rb = np.corrcoef(Pa[w], Y[w])[0, 1]
                    sc = ra - 0.0 * rb
                    # a typical window: the one whose ROAM correlation is closest to the median of this domain
                    if best is None:
                        best = []
                    best.append((ra, rb, sid, w, P[w], Pa[w], Y[w]))
        rs = np.array([b[0] for b in best])
        med = np.nanmedian(rs)
        j = int(np.nanargmin(np.abs(rs - med)))
        ra, rb, sid, w, p, pa, yy = best[j]
        t = np.arange(400) / 50
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        ax.plot(t, z(yy), color="black", lw=1.0, label="finger PPG")
        ax.plot(t, z(pa), color="#9a9a9a", lw=0.8, ls="--", label=f"ERM-CSI (r = {rb:.2f})")
        ax.plot(t, z(p), color="#4d4d4d", lw=0.8, label=f"ROAM-PPG (r = {ra:.2f})")
        ax.set_ylabel(dom)
        ax.legend(fontsize=5.6, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.25))
        info.append(dict(proto=proto, dom=dom, sid=int(sid), win=int(w), r_roam=float(ra), r_erm=float(rb)))
    axs[-1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.8)
    fig.savefig(out)
    return info


if __name__ == "__main__":
    od = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "figures")
    os.makedirs(od, exist_ok=True)
    S = json.load(open(os.path.join(RES, "roam_summary.json")))
    meta = {}
    fig_lab(S, os.path.join(od, "fig_lab.png"))
    fig_loco(S, os.path.join(od, "fig_loco.png"))
    fig_tta(S, os.path.join(od, "fig_tta.png"))
    fig_motion(S, os.path.join(od, "fig_motion.png"))
    meta["front"] = fig_front(os.path.join(od, "fig_front.png"))
    meta["examples"] = fig_examples(os.path.join(od, "fig_examples.png"))
    json.dump(meta, open(os.path.join(RES, "roam_figmeta.json"), "w"), indent=1)
