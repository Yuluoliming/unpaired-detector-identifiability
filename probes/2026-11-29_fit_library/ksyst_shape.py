"""Switch the background's linear term off (k1 = 0) and refit.

The systematic table's background-shape row.  The layer's template enters the likelihood as (k0 + k1 x) times the
same-sign shape; the alternative shape is a flat template, k1 = 0.  The background level and the twelve parameters
are refitted, so the entry is the shift of the answer under the shape assumption (a one-sided variation, not a
Gaussian one sigma).

Rows: "reproduce" (all parameters free, must equal data_fit_floor_<res>.json) and "k1_zero".

Usage: python ksyst_shape.py Z|J [iters] [tol]
Writes ksyst_shape_<res>.json next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K
import bg_like as L
import bg_joint as J8

RES = sys.argv[1] if len(sys.argv) > 1 else "Z"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3

K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]

_jac0 = K._jac


def _jac_fixed_k1(par, res, *a, **k):
    Jc = _jac0(par, res, *a, **k)
    for i in range(12 + 4 * len(K.CELLS[res])):
        if (i - 12) % 4 == 3:
            Jc[:, i] = 0.0
    return Jc


def main():
    recs = K.layer_arrays()[RES]
    base, der, S = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % RES), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    sig0 = np.array(bl["sigma_sol"], float)[:12]
    print("baseline chi2/ndf %.3f" % (bl["chi2_sol"] / bl["ndf"]), flush=True)

    out = {"res": RES, "names": K.NAMES, "baseline_par": par0.tolist(),
           "baseline_sigma": sig0.tolist(), "baseline_chi2_sol": float(bl["chi2_sol"]),
           "ndf": int(bl["ndf"]), "iters": ITERS, "tol": TOL, "rows": {}}

    # (1) reproduce, all parameters free
    o = K.fit(par0, RES, recs, data, base, der, S, N_m0, iters=ITERS, tol=TOL)
    out["rows"]["reproduce"] = {"par": o["par"].tolist(), "chi2": o["chi2_sol"],
                                "iters": o["iters"], "last": o["last_over_sigma"]}
    print("reproduce: chi2 %.3f  max |dpar|/sigma %.2e" %
          (o["chi2_sol"], float(np.max(np.abs(o["par"][:12] - par0[:12]) / sig0))), flush=True)

    # (2) k1 = 0
    par1 = par0.copy()
    for i in range(12 + 4 * len(K.CELLS[RES])):
        if (i - 12) % 4 == 3:
            par1[i] = 0.0
    f = K.fit
    K._jac = _jac_fixed_k1
    try:
        o = K.fit(par1, RES, recs, data, base, der, S, N_m0, iters=ITERS, tol=TOL)
    finally:
        K._jac = _jac0
    out["rows"]["k1_zero"] = {"par": o["par"].tolist(), "chi2": o["chi2_sol"],
                              "iters": o["iters"], "last": o["last_over_sigma"]}
    for r in ("reproduce", "k1_zero"):
        p = np.array(out["rows"][r]["par"], float)
        out["rows"][r]["entry_stat"] = ((p[:12] - par0[:12]) / sig0).tolist()
    print("k1_zero: chi2 %.3f  entries %s" %
          (o["chi2_sol"], " ".join("%+.2f" % x for x in out["rows"]["k1_zero"]["entry_stat"])), flush=True)

    json.dump(out, open(os.path.join(HERE, "ksyst_shape_%s.json" % RES), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("wrote ksyst_shape_%s.json" % RES, flush=True)


if __name__ == "__main__":
    main()
