"""Move the J/psi model's window moments by the amount a full reweighting moves them, and refit.

The systematic table still needs the truth-side row "the model sample's weights".  The fifth version of the weight
is not built into a pool yet, so this run uses an upper bound instead: the pool with its stored (old step4) weights
against the same pool with flat weights, cell by cell, as measured by jpsi_wt_sens.py at stride 20.  A change of the
weight recipe from old to fifth version is smaller than old to flat in the pT and |y| spectrum, so the shift quoted
here bounds that row rather than quoting it.

What is applied: the window mean moved by (flat - old) and the window variance scaled by (flat / old), cell by cell,
as a theta-independent offset on the model's moments.  The window share fw changes by at most 1.3 per cent, which the
per-cell yield absorbs, so fw is left alone; the twelve derivatives stay those of the stored pool, which is the
approximation this run makes.

Usage: python kweight.py J [iters] [tol]
Writes ksyst_weight_J.json next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K
import bg_like as L

RES = sys.argv[1] if len(sys.argv) > 1 else "J"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3

K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]

SENS = json.load(open(os.path.join(HERE, "jpsi_wt_sens.json"), encoding="utf-8"))["cells"]
DM = {}
for c in K.CELLS[RES]:
    o, f = SENS[str(c)]["old"], SENS[str(c)]["flat"]
    DM[c] = (f["mean"] - o["mean"], f["var"] / o["var"] - 1.0)

_mm0 = K.model_moments


def model_moments_shifted(theta, res, base, der, S):
    fw, mean, var, chg, m = _mm0(theta, res, base, der, S)
    if res == RES:
        for c, (dm, dv) in DM.items():
            mean[c] = mean[c] + dm
            var[c] = var[c] * (1.0 + dv)
    return fw, mean, var, chg, m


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

    out = {"res": RES, "names": K.NAMES, "baseline_par": par0.tolist(), "baseline_sigma": sig0.tolist(),
           "baseline_chi2_sol": float(bl["chi2_sol"]), "ndf": int(bl["ndf"]),
           "shift_applied": {str(c): {"dmean_GeV": DM[c][0], "dvar_rel": DM[c][1]} for c in K.CELLS[RES]},
           "iters": ITERS, "tol": TOL, "rows": {}}

    o_repro = K.fit(par0, RES, recs, data, base, der, S, N_m0, iters=ITERS, tol=TOL)
    K.model_moments = model_moments_shifted
    try:
        o_w = K.fit(par0, RES, recs, data, base, der, S, N_m0, iters=ITERS, tol=TOL)
    finally:
        K.model_moments = _mm0

    for tag, o in (("reproduce", o_repro), ("weight_flat", o_w)):
        entry = (o["par"][:12] - par0[:12]) / sig0
        out["rows"][tag] = {"par": o["par"].tolist(), "chi2": o["chi2_sol"], "iters": o["iters"],
                            "entry_stat": entry.tolist()}
        print("%-12s chi2 %.3f  entries %s" % (tag, o["chi2_sol"], " ".join("%+.2f" % x for x in entry)), flush=True)
    out["dchi2"] = out["rows"]["weight_flat"]["chi2"] - out["rows"]["reproduce"]["chi2"]
    json.dump(out, open(os.path.join(HERE, "ksyst_weight_%s.json" % RES), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("wrote ksyst_weight_%s.json  dchi2 %+.2f" % (RES, out["dchi2"]), flush=True)


if __name__ == "__main__":
    main()
