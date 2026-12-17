# -*- coding: utf-8 -*-
"""Which control bin disagrees with the fit, and is it the clip?

diag_draw.py finds one control bin in J/psi cells 2 and 12 with a mean residual near 1.0 while every window row
is under 0.35.  The draw clips its control-bin mean at zero (mu_c = clip(fc N_c + kv st, 0)) and the fit does not
(kfit.py:154 uses fc N_c + kv sc), and for kv < 0 the fit also drops the template noise.  This prints, per cell,
the bins where the fit prediction or the draw can go negative, plus the largest mean residuals with the numbers
that make them.

usage: python -B diag_ctrl.py   (KJD_TOYS)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kjoint_toy as KJT


def main():
    os.environ["KF_J_MODEL"] = KJT.MODEL_J
    import kfit as KF
    KJT.KF = KF
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    ref = json.load(open(os.path.join(HERE, KJT.JOINT), encoding="utf-8"))
    x_true = np.array(ref["par"], float)
    ctx = {r: KJT.setup(r) for r in KJT.RES}
    ctx["sig_delta"] = None
    rng = np.random.default_rng(20261130)
    T = int(os.environ.get("KJD_TOYS", "40"))
    acc = {}
    for it in range(T):
        for res in KJT.RES:
            b = ctx[res]
            dd = KJT.toy_draw(b, res, rng, KJT.block_par(x_true, res))
            theta, Lr, per = KF.unpack(KJT.block_par(x_true, res), res)
            for c, rec in zip(KF.CELLS[res], b["recs"]):
                N_m, N_c, k0, k1 = per[c]
                kv = k0 + k1 * rec["xc"]
                dc = np.asarray(dd[c]["dc"], float)
                sc = np.asarray(rec["sc"], float)
                fc = np.asarray(rec["fc"], float)
                mu = np.clip(fc * N_c + kv * sc, 0, None)
                sd = np.sqrt(np.maximum(dc, 1.0) + np.maximum(kv, 0.0) ** 2 * sc)
                r = (dc - mu) / sd
                key = (res, c)
                a = acc.setdefault(key, np.zeros((int(dc.size), 4)))
                a[:, 0] += r
                a[:, 1] += dc
                a[:, 2] += np.clip(fc * N_c + kv * sc, 0, 1)  # 1 when the unclipped mean is negative
                a[:, 3] += sc
    print("toys %d" % T)
    worst = []
    print("%-3s %-4s %4s %9s %9s %9s %9s %6s" % ("res", "cell", "bin", "mean_res", "mean_dc", "fit_mu", "kv", "kvneg"))
    for (res, c), a in sorted(acc.items()):
        b = ctx[res]
        k = KF.CELLS[res].index(c)
        rec = b["recs"][k]
        theta, Lr, per = KF.unpack(KJT.block_par(x_true, res), res)
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        m = a / T
        o = np.argsort(-np.abs(m[:, 0]))[:3]
        for j in o:
            print("%-3s %-4d %4d %9.3f %9.2f %9.2f %9.3f %6d"
                  % (res, c, j, m[j, 0], m[j, 1], mu[j], kv[j], int(m[j, 2] > 0.5)))
        worst.append((abs(m[o[0], 0]), res, c, int(o[0])))
    print()
    # how many bins anywhere in the sample can go negative under the fit model
    neg = []
    for res in KJT.RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(KJT.block_par(x_true, res), res)
        for c, rec in zip(KF.CELLS[res], b["recs"]):
            N_m, N_c, k0, k1 = per[c]
            kv = k0 + k1 * rec["xc"]
            mu = rec["fc"] * N_c + kv * rec["sc"]
            bad = np.flatnonzero(mu < 0)
            if bad.size:
                neg.append((res, c, bad.size, int(kv.size), int(bad[0]), float(kv[bad[0]]), float(mu[bad[0]])))
    print("bins with a negative fit prediction: %d cell-bins" % len(neg))
    for t in neg:
        print("  %s cell %d: %d of %d bins, first at %d kv %.3f mu %.2f" % t)
    print()
    print("largest mean residual: %.3f at %s cell %d bin %d" % worst[0] if worst else "none")


if __name__ == "__main__":
    main()