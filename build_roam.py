"""
build_roam.py
Generates the ROAM-PPG benchmark: for every BIDMC subject, the physiology file and one 8-min rendering per
domain (Lab, R2, R3, Obl, Sup, Light, Heavy, COTS, Ward, Home) under $CS_WORKDIR/.cache/roam/.
Set BIDMC_DIR to the unpacked PhysioNet release (bidmc-ppg-and-respiration-dataset-1.0.0).
"""
import os
import sys
import numpy as np
from multiprocessing import Pool
import radio_sim as rs
import roam_sim as sim

RAW = os.environ.get("BIDMC_DIR", "bidmc-ppg-and-respiration-dataset-1.0.0")
OUT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "roam")


def one(sid):
    os.makedirs(OUT, exist_ok=True)
    ppg, ecg, resp, meta = rs.load_record(RAW, f"bidmc{sid:02d}")
    ph = sim.physiology(ppg, ecg, resp, sid)
    np.savez(os.path.join(OUT, f"phys{sid:02d}.npz"), y=ph["y"], onset=ph["onset"], rpeak=ph["rpeak"],
             feet=ph["feet"], resp_ref=ph["resp_ref"])
    for dom in sim.DOMAINS:
        f = os.path.join(OUT, f"s{sid:02d}_{dom}.npz")
        if os.path.exists(f):
            continue
        D = sim.render(ph, sid, dom)
        np.savez(f, **D)
    return sid


if __name__ == "__main__":
    sids = [int(a) for a in sys.argv[1:]] or list(range(1, 54))
    with Pool(2) as p:
        for s in p.imap_unordered(one, sids):
            print("done", s, flush=True)
