# -*- coding: utf-8 -*-
"""Which row of the joint fit has a nonzero mean residual under the toy draws?

If the draw and the fit's prediction agree at the truth, every row's mean over toys is zero; the joint closure's
pull means up to 1.0 sigma say at least one does not.  This prints, per resonance and cell, the mean residual of
the control-bin block, the four window rows and the tail row.

usage: python -B diag_draw.py   (KJD_TOYS)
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
    for res in KJT.RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(KJT.block_par(x_true, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(KJT.block_par(x_true, res), res, b["recs"], b["data"], b["base"], b["der"],
                                 b["S"], b["N_m0"], b["C4"], None).size
    # the joint residual vector is [Z block | J block]; each block ends with its 12 prior rows and its own
    # delta rows, so the next resonance starts at the cumulative row count, not at the sum of the cell rows.
    starts = {}
    _i = 0
    for res in KJT.RES:
        starts[res] = _i
        _i += int(ctx[res]["nrow"])
    rng = np.random.default_rng(20261130)
    T = int(os.environ.get("KJD_TOYS", "40"))
    acc = {}
    for it in range(T):
        for res in KJT.RES:
            b = ctx[res]
            dd = KJT.toy_draw(b, res, rng, KJT.block_par(x_true, res))
            for c, d in dd.items():
                d0 = b["data"][c]
                d0["n_tot"] = float(d["n_tot"])
                d0["mom"] = np.array(d["mom"], float)
                d0["dc"] = np.array(d["dc"], float)
        rr = KJT.r_of(x_true, ctx)
        for res in KJT.RES:
            b = ctx[res]
            i = starts[res]
            for c, rec in zip(KF.CELLS[res], b["recs"]):
                nb = int(len(rec["dc"]))
                key = (res, c)
                a = acc.setdefault(key, np.zeros(nb + 5))
                a[:nb] += rr[i:i + nb]
                a[nb:nb + 4] += rr[i + nb:i + nb + 4]
                a[nb + 4] += rr[i + nb + 4]
                i += nb + 5
    print("toys %d" % T)
    print("%-3s %-4s %8s %8s %8s %8s %8s" % ("res", "cell", "ctrl_max", "n_tot", "mean", "var", "charge"))
    for (res, c), a in acc.items():
        m = a / T
        nb = m.size - 5
        print("%-3s %-4d %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (res, c, float(np.max(np.abs(m[:nb]))), m[nb], m[nb + 1], m[nb + 2], m[nb + 3]))
    i = 0
    tot = 0.0
    for res in KJT.RES:
        b = ctx[res]
        for c, rec in zip(KF.CELLS[res], b["recs"]):
            nb = int(len(rec["dc"]))
            tot += 0.0
    out = {}
    for (res, c), a in acc.items():
        m = a / T
        nb = m.size - 5
        out["%s_%d" % (res, c)] = {"ctrl_max": float(np.max(np.abs(m[:nb]))),
                                 "n_tot": float(m[nb]), "mean": float(m[nb + 1]),
                                 "var": float(m[nb + 2]), "charge": float(m[nb + 3])}
    outp = os.environ.get("KJD_OUT")
    if outp:
        json.dump({"toys": T, "seed": 20261130, "rows": out}, open(outp, "w", encoding="utf-8"), indent=1)
        print("wrote %s" % outp)


if __name__ == "__main__":
    main()