"""Refit J/psi with the model's window moments moved to the fifth-version weights.

The shift is measured on the same pool with the same draws (kv5.py, stride 20): old weights against fifth version,
cell by cell, mean difference and variance ratio.  It enters as a theta-independent offset, exactly as the
old-to-flat bound in kweight.py, so the two entries are directly comparable.

Usage: python kv5_fit.py [iters] [tol].  Writes ksyst_v5_J.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K

RES = "J"
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]

S = json.load(open(os.path.join(HERE, "kv5_shift.json"), encoding="utf-8"))
DM = {}
OLD = {int(round(float(k))): v for k, v in S["old"].items()}
NEW = {int(round(float(k))): v for k, v in S["v5"].items()}
for c in K.CELLS[RES]:
    o, f = OLD[c], NEW[c]
    DM[c] = (f["mean"] - o["mean"], f["var"] / o["var"] - 1.0)
_mm0 = K.model_moments


def model_moments_shifted(theta, res, base, der, S_):
    fw, mean, var, chg, m = _mm0(theta, res, base, der, S_)
    if res == RES:
        for c, (dm, dv) in DM.items():
            mean[c] = mean[c] + dm
            var[c] = var[c] * (1.0 + dv)
    return fw, mean, var, chg, m


def main():
    recs = K.layer_arrays()[RES]
    base, der, Sd = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % RES), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    sig0 = np.array(bl["sigma_sol"], float)[:12]
    out = {"res": RES, "names": K.NAMES, "baseline_chi2_sol": float(bl["chi2_sol"]), "ndf": int(bl["ndf"]),
           "shift_measured": {str(c): {"dmean_GeV": DM[c][0], "dvar_rel": DM[c][1]} for c in K.CELLS[RES]},
           "iters": ITERS, "tol": TOL, "rows": {}}
    o_repro = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=ITERS, tol=TOL)
    K.model_moments = model_moments_shifted
    try:
        o_v5 = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=ITERS, tol=TOL)
    finally:
        K.model_moments = _mm0
    for tag, o in (("reproduce", o_repro), ("weight_v5", o_v5)):
        entry = (o["par"][:12] - par0[:12]) / sig0
        out["rows"][tag] = {"par": o["par"].tolist(), "chi2": o["chi2_sol"], "iters": o["iters"], "entry_stat": entry.tolist()}
        print("%-10s chi2 %.3f  entries %s" % (tag, o["chi2_sol"], " ".join("%+.2f" % x for x in entry)), flush=True)
    out["dchi2"] = out["rows"]["weight_v5"]["chi2"] - out["rows"]["reproduce"]["chi2"]
    json.dump(out, open(os.path.join(HERE, "ksyst_v5_J.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote ksyst_v5_J.json  dchi2 %+.2f" % out["dchi2"], flush=True)
    for c in K.CELLS[RES]:
        print("  cell %2d  dmean %+7.3f MeV  dvar %+6.2f %%  (flat bound: see ksyst_weight_J.json)" % (
              c, 1e3 * DM[c][0], 100.0 * DM[c][1]))


if __name__ == "__main__":
    main()