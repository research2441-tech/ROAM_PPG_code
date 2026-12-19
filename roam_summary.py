"""
roam_summary.py
Aggregates results/roam_windows.csv.gz into the numbers reported in the paper (results/roam_summary.json).
Subject-level means first (windows -> subject), then mean and SD across subjects; usable-window percentages pool
windows. In the ten-domain protocols (LAB, MD) every method is summarised on the first session of each subject,
the session on which the entropy-based adaptation modes were run; LOCO protocols use both sessions.
"""
import os
import json
import numpy as np
import pandas as pd
from roam_analyse import paired, holm, RES

LABEL = {("erm_csi", "none"): "ERM-CSI", ("mix_csi", "none"): "MixStyle-CSI", ("erm_phase", "none"): "Phase-MSF",
         ("erm_msf", "none"): "ERM-MSF", ("rga_csi", "none"): "RGA-CSI", ("roam", "none"): "ROAM-DG",
         ("roam", "bn"): "ROAM-DG+BN", ("roam", "tent_wide"): "ROAM-DG+Tent-wide", ("roam", "tent_card"): "ROAM-DG+Tent-card",
         ("roam", "roam_tta"): "ROAM-PPG", ("roam_in", "none"): "ROAM-in",
         ("erm_csi", "bn"): "ERM-CSI+BN", ("erm_csi", "tent_wide"): "ERM-CSI+Tent-wide",
         ("erm_csi", "tent_card"): "ERM-CSI+Tent-card", ("erm_csi", "roam_tta"): "ERM-CSI+ROAM-TTA",
         ("erm_csi", "bn_mix"): "ERM-CSI+BN-mix", ("roam", "bn_mix"): "ROAM-DG+BN-mix"}
HOLD = {"LOCO_R": "R3", "LOCO_P": "Sup", "LOCO_M": "Heavy", "LOCO_H": "COTS"}
MAIN = ["ERM-CSI", "MixStyle-CSI", "ERM-MSF", "RGA-CSI", "ROAM-DG", "ROAM-PPG"]


def subj(df):
    g = df.groupby("sid").agg(r=("r", "mean"), hr=("hr_err", "mean"), uhr=("usable_hr", "mean"), uibi=("usable_ibi", "mean"),
                              lock=("resp_lock", "mean"))
    return g


def summ(df):
    g = subj(df)
    return dict(r=float(g.r.mean()), r_sd=float(g.r.std()), hr=float(g.hr.mean()), hr_sd=float(g.hr.std()),
                uhr=float(100 * df.usable_hr.mean()), uibi=float(100 * df.usable_ibi.mean()), lock=float(100 * df.resp_lock.mean()),
                n_sub=int(len(g)), n_win=int(len(df)))


def main():
    W = pd.read_csv(os.path.join(RES, "roam_windows.csv.gz"))
    W["label"] = [LABEL.get((m, d)) for m, d in zip(W.method, W["mode"])]
    W = W[W.label.notna()]
    S = {}
    # ---------------- LOCO
    S["loco"] = {}
    for proto, dom in HOLD.items():
        D = W[(W.proto == proto) & (W.dom == dom)]
        S["loco"][proto] = {lab: summ(D[D.label == lab]) for lab in sorted(D.label.unique())}
    # in-domain reference for each hold-out from MD (session 0, all methods trained with that domain)
    S["md_ref"] = {}
    for proto, dom in HOLD.items():
        D = W[(W.proto == "MD") & (W.dom == dom) & (W.ses == 0)]
        S["md_ref"][dom] = {lab: summ(D[D.label == lab]) for lab in sorted(D.label.unique())}
    # ---------------- LAB and MD per domain (session 0)
    for proto in ("LAB", "MD"):
        S[proto.lower()] = {}
        D = W[(W.proto == proto) & (W.ses == 0)]
        for dom in D.dom.unique():
            Dd = D[D.dom == dom]
            S[proto.lower()][dom] = {lab: summ(Dd[Dd.label == lab]) for lab in sorted(Dd.label.unique())}
    # ---------------- statistics: ROAM-PPG against every alternative on each hold-out, Holm within protocol
    S["stats"] = {}
    for proto, dom in HOLD.items():
        D = W[(W.proto == proto) & (W.dom == dom)]
        if "ROAM-PPG" not in set(D.label):
            continue
        ref = subj(D[D.label == "ROAM-PPG"])
        rows = []
        for lab in sorted(D.label.unique()):
            if lab == "ROAM-PPG":
                continue
            other = subj(D[D.label == lab]).reindex(ref.index)
            for met in ("uhr", "r"):
                p, rb, wins, n = paired(ref[met].values, other[met].values)
                rows.append(dict(vs=lab, metric=met, p=p, rb=rb, wins=wins, n=n,
                                 diff=float(np.nanmedian(ref[met].values - other[met].values))))
        for met in ("uhr", "r"):
            idx = [i for i, r in enumerate(rows) if r["metric"] == met and np.isfinite(r["p"])]
            adj = holm([rows[i]["p"] for i in idx])
            for i, a in zip(idx, adj):
                rows[i]["p_holm"] = float(a)
        S["stats"][proto] = rows
    # LAB statistics on shifted domains: ROAM-PPG vs ERM-CSI per domain (session 0)
    S["stats_lab"] = {}
    D = W[(W.proto == "LAB") & (W.ses == 0)]
    rows = []
    for dom in sorted(D.dom.unique()):
        a = subj(D[(D.dom == dom) & (D.label == "ROAM-PPG")])
        b = subj(D[(D.dom == dom) & (D.label == "ERM-CSI")]).reindex(a.index)
        if len(a) == 0:
            continue
        p, rb, wins, n = paired(a.uhr.values, b.uhr.values)
        rows.append(dict(dom=dom, p=p, rb=rb, wins=wins, n=n, diff=float(np.nanmedian(a.uhr.values - b.uhr.values))))
    adj = holm([r["p"] if np.isfinite(r["p"]) else 1.0 for r in rows])
    for r, x in zip(rows, adj):
        r["p_holm"] = float(x)
    S["stats_lab"] = rows
    # ---------------- planned paired comparisons (Holm within each hold-out and metric)
    PAIRS = [("ERM-CSI+ROAM-TTA", "ERM-CSI"), ("ERM-CSI+BN", "ERM-CSI"), ("ERM-CSI+BN-mix", "ERM-CSI"),
             ("ROAM-PPG", "ROAM-DG"), ("ROAM-PPG", "ROAM-DG+Tent-wide"), ("ROAM-PPG", "ROAM-DG+Tent-card"),
             ("ROAM-DG", "ERM-CSI"), ("RGA-CSI", "ERM-CSI"), ("ERM-MSF", "ERM-CSI"), ("MixStyle-CSI", "ERM-CSI"),
             ("Phase-MSF", "ERM-CSI"), ("ROAM-in", "ROAM-DG"), ("ERM-CSI+ROAM-TTA", "ROAM-PPG")]
    S["pairs"] = {}
    for proto, dom in HOLD.items():
        D = W[(W.proto == proto) & (W.dom == dom)]
        labs = set(D.label)
        rows = []
        for a, b in PAIRS:
            if a not in labs or b not in labs:
                continue
            A_, B_ = subj(D[D.label == a]), subj(D[D.label == b])
            B_ = B_.reindex(A_.index)
            for met in ("uhr", "uibi", "r"):
                p, rb, wins, n = paired(A_[met].values, B_[met].values)
                rows.append(dict(a=a, b=b, metric=met, p=p, rb=rb, wins=wins, n=n,
                                 diff=float(np.nanmean(A_[met].values - B_[met].values))))
        for met in ("uhr", "uibi", "r"):
            idx = [i for i, r in enumerate(rows) if r["metric"] == met and np.isfinite(r["p"])]
            for i, x in zip(idx, holm([rows[i]["p"] for i in idx])):
                rows[i]["p_holm"] = float(x)
        S["pairs"][proto] = rows
    # LAB and MD, per domain (session 0): adaptation of the CSI baseline and ROAM-PPG against ERM-CSI
    for proto in ("LAB", "MD"):
        D = W[(W.proto == proto) & (W.ses == 0)]
        rows = []
        for dom in sorted(D.dom.unique()):
            Dd = D[D.dom == dom]
            for a, b in (("ERM-CSI+ROAM-TTA", "ERM-CSI"), ("ROAM-PPG", "ERM-CSI"), ("ROAM-DG", "ERM-CSI")):
                if a not in set(Dd.label) or b not in set(Dd.label):
                    continue
                A_, B_ = subj(Dd[Dd.label == a]), subj(Dd[Dd.label == b]).reindex(subj(Dd[Dd.label == a]).index)
                for met in ("uhr", "r"):
                    p, rb, wins, n = paired(A_[met].values, B_[met].values)
                    rows.append(dict(dom=dom, a=a, b=b, metric=met, p=p, rb=rb, wins=wins, n=n,
                                     diff=float(np.nanmean(A_[met].values - B_[met].values))))
        for key in set((r["a"], r["metric"]) for r in rows):
            idx = [i for i, r in enumerate(rows) if (r["a"], r["metric"]) == key and np.isfinite(r["p"])]
            for i, x in zip(idx, holm([rows[i]["p"] for i in idx])):
                rows[i]["p_holm"] = float(x)
        S[f"pairs_{proto.lower()}"] = rows
    # ---------------- motion breakdown (speed tertiles of windows in Heavy under LOCO_M)
    S["motion"] = {}
    D = W[(W.proto == "LOCO_M") & (W.dom == "Heavy")]
    if len(D):
        q = np.nanpercentile(D.speed, [33.3, 66.7])
        D = D.assign(bin=np.digitize(D.speed, q))
        for lab in ("ERM-CSI", "ERM-CSI+ROAM-TTA", "MixStyle-CSI", "ROAM-DG", "ROAM-PPG", "Phase-MSF"):
            Dl = D[D.label == lab]
            S["motion"][lab] = [dict(uhr=float(100 * Dl[Dl.bin == b].usable_hr.mean()), r=float(Dl[Dl.bin == b].r.mean()),
                                     speed=float(Dl[Dl.bin == b].speed.median())) for b in range(3)]
        S["motion_edges"] = [float(x) for x in q]
        S["talk"] = {lab: dict(talk=float(100 * D[(D.label == lab) & D.talk].usable_hr.mean()),
                               quiet=float(100 * D[(D.label == lab) & ~D.talk].usable_hr.mean()))
                     for lab in ("ERM-CSI", "ERM-CSI+ROAM-TTA", "ROAM-PPG")}
    # ---------------- model-free reference
    MF = pd.read_csv(os.path.join(RES, "roam_modelfree.csv.gz"))
    S["modelfree"] = {dom: float(100 * MF[MF.dom == dom].usable_hr.mean()) for dom in MF.dom.unique()}
    # ---------------- safeguard activity: share of sessions in which the safeguard reverted and stopped adaptation
    import glob
    from roam_analyse import RUNS
    st = {}
    for fn in glob.glob(os.path.join(RUNS, "*.npz")):
        D = np.load(fn)
        if "stops_roam_tta" in D.files:
            base = os.path.basename(fn)[:-4]
            proto = "_".join(base.split("_")[:2]) if base.startswith("LOCO") else base.split("_")[0]
            method = base[len(proto) + 1:].rsplit("_f", 1)[0]
            v = D["stops_roam_tta"]
            a = st.setdefault(f"{proto}|{method}", [0, 0, []])
            a[0] += int((v >= 0).sum())
            a[1] += int(len(v))
            a[2] += [int(x) for x in v if x >= 0]
    S["safeguard"] = {k: dict(stopped=v[0], sessions=v[1], pct=100 * v[0] / max(v[1], 1),
                              median_step=float(np.median(v[2])) if v[2] else None) for k, v in st.items()}
    # ---------------- adaptation stops
    S["n_windows"] = int(len(W))
    json.dump(S, open(os.path.join(RES, "roam_summary.json"), "w"), indent=1, default=float)
    print("sections:", ", ".join(S))


if __name__ == "__main__":
    main()
