"""
roam_tta_eval.py
Test-time adaptation stage, run after training: loads each trained model (ROAM-DG in every protocol, ERM-CSI in the
LOCO protocols), applies the adaptation modes episodically to every test session (first session only in LAB and MD)
and writes the predictions and safeguard diagnostics into the run file.
Usage: python roam_tta_eval.py <worker> <n_workers>
"""
import os
import sys
import glob
import time
import numpy as np
import torch
import roam_sim as sim
import roam_train as rt
from roam_models import SynthNet

MODES = ["bn", "bn_mix", "tent_wide", "tent_card", "roam_tta"]
MODES_10 = ["roam_tta"]                   # ten-domain protocols: ROAM adaptation only
MODES_E = ["bn", "bn_mix", "roam_tta"]     # CSI baseline in the LOCO protocols


def todo():
    out = []
    for fn in sorted(glob.glob(os.path.join(rt.OUT, "*.npz"))):
        base = os.path.basename(fn)[:-4]
        proto = "_".join(base.split("_")[:2]) if base.startswith("LOCO") else base.split("_")[0]
        rest = base[len(proto) + 1:]
        method, fold = rest.rsplit("_f", 1)
        if method in ("roam", "erm_csi"):
            out.append((fn, proto, method, int(fold)))
    return out


def run(job):
    fn, proto, method, k = job
    D = dict(np.load(fn))
    if D.get("tta_done") is not None:
        return
    # drop adaptation outputs written during training by an earlier implementation
    for key in [k for k in D if k.startswith("p_") and not k.startswith("p_none_")] + [k for k in D if k.startswith("stops_")]:
        del D[key]
    cfg = rt.METHODS[method]
    net = SynthNet(rt.CIN[cfg["front"]], mixstyle=cfg["mix"])
    net.load_state_dict(torch.load(fn.replace(".npz", ".pt")))
    net.eval()
    test_sids = rt.folds()[k]
    stops, nlock = [], []
    t0 = time.time()
    for sid in test_sids:
        for dom in rt.PROTOCOLS[proto][1]:
            for ses, (Qw, Y, a) in enumerate(rt.test_windows(sid, dom)):
                if proto in ("LAB", "MD") and ses == 1:
                    continue
                x = rt.features(Qw, cfg["front"])
                for mode in (MODES_10 if proto in ("LAB", "MD") else (MODES if method == "roam" else MODES_E)):
                    yh, info = rt.adapt(net, x, Qw, mode)
                    D[f"p_{mode}_{sid}_{dom}_{ses}"] = yh.astype(np.float16)
                    if mode == "roam_tta":
                        stops.append(info.get("stopped", -1))
    D["stops_roam_tta"] = np.array(stops, np.int16)
    D["tta_done"] = np.int8(1)
    D["t_tta"] = np.float32(time.time() - t0)
    np.savez_compressed(fn, **D)
    print(os.path.basename(fn), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    w, n = int(sys.argv[1]), int(sys.argv[2])
    jobs = todo()
    for j in jobs[w::n]:
        run(j)
