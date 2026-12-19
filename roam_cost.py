"""
roam_cost.py — parameters, multiply-accumulates and single-thread CPU latency of the front end, the synthesis
network and one adaptation episode (29 windows). Writes results/roam_cost.json.
"""
import os
import json
import time
import numpy as np
import torch
import roam_front as fe
import roam_train as rt
from roam_models import SynthNet
from roam_analyse import RES

torch.set_num_threads(1)


def macs(net, cin):
    tot = 0

    def hook(m, i, o):
        nonlocal tot
        if isinstance(m, torch.nn.Conv1d):
            tot += o.numel() * m.in_channels // m.groups * m.kernel_size[0]
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, torch.nn.Conv1d)]
    with torch.no_grad():
        net(torch.zeros(1, cin, 496))
    for h in hs:
        h.remove()
    return tot


def timeit(fn, n=20):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


def main():
    Qw, Y, a = rt.test_windows(5, "Heavy")[0]
    out = {}
    for front, cin in rt.CIN.items():
        net = SynthNet(cin).eval()
        out[front] = dict(params=int(sum(p.numel() for p in net.parameters())), macs=int(macs(net, cin)))
    net = SynthNet(rt.CIN["msf"]).eval()
    one = Qw[:1]
    out["lat_front_ms"] = timeit(lambda: fe.csi_macro(one))
    out["lat_net_ms"] = timeit(lambda: net(fe.csi_macro(one)).detach())
    x = fe.csi_macro(Qw)
    out["lat_tta_session_s"] = timeit(lambda: rt.adapt(net, x, Qw, "roam_tta"), n=3) / 1000
    out["lat_bn_session_s"] = timeit(lambda: rt.adapt(net, x, Qw, "bn"), n=3) / 1000
    out["bn_affine_params"] = int(sum(p.numel() for p in __import__("roam_models").bn_params(net)))
    json.dump(out, open(os.path.join(RES, "roam_cost.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
