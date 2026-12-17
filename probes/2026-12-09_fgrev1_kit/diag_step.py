# -*- coding: utf-8 -*-
"""FGREV1 diagnosis: why GN directional derivative and finite difference of the exact objective differ in some directions (smoke, CPU)."""
import sys
sys.argv += ["--smoke", "--cpu"]
import json, os
import numpy as np
import dump_inputs as D
import torch
torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")
M, ND, S2, SP, G, R, T64, WI, KSS = D.M, D.ND, D.S2, D.SP, D.G, D.R, D.T64, D.WI, D.KSS
IN = os.path.join(D.OUT, "inputs")
x = T64(np.load(os.path.join(IN, "x_stored.npy")))
xa = T64(np.load(os.path.join(IN, "x_pass1.npy")))
dirs = np.load(os.path.join(IN, "fd_directions.npy"))
maps = M.load_map()
chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
k = D.DA.model_kinematics(D.NJ.RES["Z"]["cache"])
pw = G.pair_pass(G.load_map(os.path.join(D.GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
chz.w = chz.w * T64(pw)
D.SP.install("wide")
for ch in (chz, chj):
    ch.mode = M.MAIN
    ch.set_split(True)
    ch.point(xa)
blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
data = [blocks[0].data(WI, kss=KSS), blocks[1].data(WI)]
Pt = T64(np.asarray(D.P_total) if hasattr(D, "P_total") else SP.matrix(D.ND.ELL, *SP.rule_widths(D.ND.ELL)))


def parts(xx):
    out = []
    for B, d in zip(blocks, data):
        st = B.stats(xx)
        out.append(B.chi2(st, d) + [int(d["ok"].sum())])
    return out, float(xx @ (Pt @ xx))


def F(xx):
    p, pr = parts(xx)
    return sum(sum(a[:3]) for a in p) + pr


g, H = D.gn_terms(blocks, data, x, Pt)
gn = D.cpu(g)
h = 1e-4
f0 = F(x)
for kk in (0, 2):
    u = dirs[kk]
    slope = -2.0 * float(u @ gn)
    ts = np.linspace(-2 * h, 2 * h, 41)
    fs = np.array([F(x + float(t) * T64(u)) for t in ts])
    dev = fs - f0 - ts * slope
    print("direction %d: GN slope %.5g; f(t)-f(0)-t*slope min %.3e max %.3e" % (kk, slope, dev.min(), dev.max()))
    jumps = np.diff(dev)
    big = int(np.argmax(np.abs(jumps)))
    print("  largest single step between t=%.2e and %.2e: %.3e (median step %.3e)" % (ts[big], ts[big + 1], jumps[big], np.median(np.abs(jumps))))
    for hh in (1e-5, 1e-4, 1e-3):
        fd = (F(x + hh * T64(u)) - F(x - hh * T64(u))) / (2 * hh)
        print("  h=%.0e FD %.5g" % (hh, fd))
    if kk == 0:
        a, b = ts[big], ts[big + 1]
        pa, pra = parts(x + float(a) * T64(u))
        pb, prb = parts(x + float(b) * T64(u))
        for nm, A_, B_ in zip(("Z", "J"), pa, pb):
            print("  block %s parts [phi, mean, var, rows_used] before %s after %s" % (nm, ["%.5f" % v for v in A_[:3]] + [A_[3]], ["%.5f" % v for v in B_[:3]] + [B_[3]]))
        print("  prior before %.5f after %.5f" % (pra, prb))
        # which rows change: group rows y/mu/v, S0, neff, ok
        for nm, B, d in zip(("Z", "J"), blocks, data):
            s1, s2 = B.stats(x + float(a) * T64(u)), B.stats(x + float(b) * T64(u))
            for key in ("mu", "v", "S0", "neff"):
                dd = np.abs(D.cpu(s2[key]) - D.cpu(s1[key]))
                i = int(np.argmax(dd))
                print("  %s %s: largest change %.3e at group %d (value %.6g)" % (nm, key, dd[i], i, D.cpu(s1[key])[i]))
            dm = np.abs(D.cpu(s2["mean"]) - D.cpu(s1["mean"]))
            i = int(np.argmax(dm))
            print("  %s phi-row mean: largest change %.3e at row %d" % (nm, dm[i], i))
            ds = np.abs(D.cpu(s2["Gs"]) - D.cpu(s1["Gs"])).max(axis=1)
            print("  %s Gs largest change per component %s ; Bn change %s" % (nm, np.array2string(ds, precision=2), np.array2string(np.abs(D.cpu(s2["Bn"]) - D.cpu(s1["Bn"])).max(axis=1), precision=2)))
