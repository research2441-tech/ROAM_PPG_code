"""Supplementary analyses on the window table: per-fold consistency, heart-rate agreement and usable windows by context.
Writes results/roam_extra.json and, with a folder argument, fig_context.png."""
import json
import os
import sys

import numpy as np
import pandas as pd

RES = os.path.join(os.environ.get("CS_WORKDIR", "."), "results")
HOLD = {"LOCO_R": "R3", "LOCO_P": "Sup", "LOCO_M": "Heavy", "LOCO_H": "COTS"}
SEL = {"ERM-CSI": ("erm_csi", "none"), "ERM-CSI+ROAM-TTA": ("erm_csi", "roam_tta"),
       "ROAM-DG": ("roam", "none"), "ROAM-PPG": ("roam", "roam_tta")}


def loco_windows(W):
    keep = []
    for proto, dom in HOLD.items():
        keep.append(W[(W.proto == proto) & (W.dom == dom)])
    D = pd.concat(keep)
    D["label"] = None
    for lab, (m, md) in SEL.items():
        D.loc[(D.method == m) & (D["mode"] == md), "label"] = lab
    return D[D.label.notna()].copy()


def per_fold(D):
    out = {}
    for proto in HOLD:
        out[proto] = {}
        for lab in SEL:
            g = D[(D.proto == proto) & (D.label == lab)].groupby("fold").usable_hr.mean() * 100
            out[proto][lab] = [float(g.get(k, np.nan)) for k in range(3)]
    return out


def agreement(D):
    out = {}
    for lab in ("ERM-CSI", "ERM-CSI+ROAM-TTA"):
        x = D[D.label == lab]
        d = 60 * (x.f_out - x.f_hr)
        m = 60 * (x.f_out + x.f_hr) / 2
        u = x.usable_hr.astype(bool)
        loa = lambda v: [float(v.mean() - 1.96 * v.std()), float(v.mean() + 1.96 * v.std())]
        out[lab] = dict(bias=float(d.mean()), loa=loa(d), mae=float(d.abs().mean()), median_abs=float(d.abs().median()),
                        harmonic_low=float(100 * ((x.f_out / x.f_hr - 0.5).abs() < 0.08).mean()),
                        harmonic_high=float(100 * ((x.f_out / x.f_hr - 2.0).abs() < 0.15).mean()),
                        bias_usable=float(d[u].mean()), loa_usable=loa(d[u]), n=int(len(x)))
        out[lab]["_d"] = d.values.tolist()
        out[lab]["_m"] = m.values.tolist()
    return out


def context(D):
    out = {"room": {}, "walk": {}}
    for lab in ("ERM-CSI", "ERM-CSI+ROAM-TTA"):
        x = D[D.label == lab]
        out["room"][lab] = {r: float(100 * g.usable_hr.mean()) for r, g in x.groupby("room")}
        out["walk"][lab] = {str(bool(w)): float(100 * g.usable_hr.mean()) for w, g in x.groupby("walk")}
    return out


def subject_gain(D):
    from scipy.stats import spearmanr
    out = {}
    allb, allg = [], []
    for proto in HOLD:
        x = D[D.proto == proto]
        b = x[x.label == "ERM-CSI"].groupby("sid").usable_hr.mean() * 100
        t = x[x.label == "ERM-CSI+ROAM-TTA"].groupby("sid").usable_hr.mean() * 100
        g = (t - b).reindex(b.index)
        out[proto] = dict(base=b.tolist(), gain=g.tolist(), n_up=int((g > 0).sum()), n_down=int((g < 0).sum()), n_tie=int((g == 0).sum()))
        allb += b.tolist()
        allg += g.tolist()
    rho, p = spearmanr(allb, allg)
    out["pooled"] = dict(rho=float(rho), p=float(p), n=len(allb), n_down=int(sum(1 for v in allg if v < 0)),
                         worst=float(min(allg)), best=float(max(allg)))
    return out


def fig_gain(E, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    mk = {"LOCO_R": ("o", "white"), "LOCO_P": ("s", "0.6"), "LOCO_M": ("^", "black"), "LOCO_H": ("D", "0.85")}
    for p, dom in HOLD.items():
        v = E["subject_gain"][p]
        ax.scatter(v["base"], v["gain"], s=12, marker=mk[p][0], facecolor=mk[p][1], edgecolor="black", lw=0.5, label=dom)
    ax.axhline(0, color="0.4", lw=0.7, ls="--")
    ax.set_xlabel("Usable HR windows without adaptation (%)")
    ax.set_ylabel("Gain from adaptation (points)")
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handletextpad=0.2, columnspacing=0.8)
    fig.savefig(os.path.join(folder, "fig_gain.png"))


def fig(E, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    A = E["agreement"]["ERM-CSI+ROAM-TTA"]
    d, m = np.array(A["_d"]), np.array(A["_m"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    hb = ax.hexbin(m, d, gridsize=55, cmap="Greys", bins="log", mincnt=1, extent=(35, 160, -80, 80), linewidths=0)
    ax.axhline(A["bias"], color="black", lw=0.9)
    for v in A["loa"]:
        ax.axhline(v, color="black", lw=0.8, ls="--")
    for v in A["loa_usable"]:
        ax.axhline(v, color="0.45", lw=0.8, ls=":")
    ax.set_xlim(35, 160)
    ax.set_ylim(-80, 80)
    ax.set_xlabel("Mean of synthesised and reference HR (bpm)")
    ax.set_ylabel("Synthesised − reference HR (bpm)")
    cb = fig.colorbar(hb, ax=ax, pad=0.01)
    cb.set_label("Windows (log)")
    ax.text(-0.17, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=8)
    ax = axs[1]
    C = E["context"]
    groups = [("office", "Office"), ("ward", "Ward room"), ("home", "Home room")]
    labs = ["ERM-CSI", "ERM-CSI+ROAM-TTA"]
    x = np.arange(len(groups) + 2)
    names = [g[1] for g in groups] + ["No passer-by", "Passer-by"]
    for i, lab in enumerate(labs):
        v = [C["room"][lab].get(g, np.nan) for g, _ in groups] + [C["walk"][lab].get("False", np.nan), C["walk"][lab].get("True", np.nan)]
        ax.bar(x - 0.2 + 0.4 * i, v, 0.38, color=["black", "white"][i], edgecolor="black", lw=0.5, hatch=["", "////"][i],
               label=lab.replace("+ROAM-TTA", " + adaptation"))
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Usable HR windows (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6, loc="upper right", frameon=False)
    ax.text(-0.15, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=8)
    fig.tight_layout(w_pad=2)
    fig.savefig(os.path.join(folder, "fig_context.png"))


def main():
    W = pd.read_csv(os.path.join(RES, "roam_windows.csv.gz"))
    D = loco_windows(W)
    E = dict(per_fold=per_fold(D), agreement=agreement(D), context=context(D), subject_gain=subject_gain(D))
    if len(sys.argv) > 1:
        fig(E, sys.argv[1])
        fig_gain(E, sys.argv[1])
    for lab in E["agreement"]:
        E["agreement"][lab].pop("_d")
        E["agreement"][lab].pop("_m")
    json.dump(E, open(os.path.join(RES, "roam_extra.json"), "w"), indent=1)
    print(json.dumps(E, indent=1)[:3000])


if __name__ == "__main__":
    main()
