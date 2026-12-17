"""Refit Z with the model's window moments moved to the data-stage weight (A, then A x T x U).

The shift is measured on the pool with the same draws (zuw.py, stride 2), cell by cell: the difference of the window
mean and the ratio of the window variance.  It enters as a theta-independent offset, as in kv5_fit.py and
ksyst_weight_J (kweight.py), so the entries are comparable with the J/psi weight rows.

Two rows are produced: A alone (the angular weight, whose moment shift zang.py measured) and A x T x U (the nominal
data-stage model).  The baseline is the unweighted pool, i.e. data_fit_floor_Z.json.

Usage: python zuw_fit.py [iters] [tol].  Writes ksyst_weight_Z.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402

RES = "Z"
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]

Z = json.load(open(os.path.join(HERE, "zuw.json"), encoding="utf-8"))
DM = {}
for lab in ("A", "ATU"):
    DM[lab] = {}
    for c in K.CELLS[RES]:
        s = Z["shift"][lab][str(c)]
        DM[lab][c] = (s["dmean"], s["dvar"])
_mm0 = K.model_moments


def shifted(lab):
    def model_moments_shifted(theta, res, base, der, S_):
        fw, mean, var, chg, m = _mm0(theta, res, base, der, S_)
        if res == RES:
            for c, (dm, dv) in DM[lab].items():
                mean[c] = mean[c] + dm
                var[c] = var[c] * (1.0 + dv)
        return fw, mean, var, chg, m
    return model_moments_shifted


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
           "shift_measured": {lab: {str(c): {"dmean_GeV": DM[lab][c][0], "dvar_rel": DM[lab][c][1]}
                                    for c in K.CELLS[RES]} for lab in DM},
           "iters": ITERS, "tol": TOL, "rows": {}}
    o_repro = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=ITERS, tol=TOL)
    out["rows"]["reproduce"] = {"par": o_repro["par"].tolist(), "chi2": o_repro["chi2_sol"],
                                "entry_stat": ((o_repro["par"][:12] - par0[:12]) / sig0).tolist()}
    print("%-10s chi2 %.3f  entries %s" % ("reproduce", o_repro["chi2_sol"],
                                           " ".join("%+.2f" % x for x in out["rows"]["reproduce"]["entry_stat"])), flush=True)
    for lab in ("A", "ATU"):
        K.model_moments = shifted(lab)
        try:
            o = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=ITERS, tol=TOL)
        finally:
            K.model_moments = _mm0
        e = (o["par"][:12] - par0[:12]) / sig0
        out["rows"][lab] = {"par": o["par"].tolist(), "chi2": o["chi2_sol"], "entry_stat": e.tolist()}
        print("%-10s chi2 %.3f  entries %s" % (lab, o["chi2_sol"], " ".join("%+.2f" % x for x in e)), flush=True)
    out["dchi2"] = {lab: out["rows"][lab]["chi2"] - out["rows"]["reproduce"]["chi2"] for lab in ("A", "ATU")}
    json.dump(out, open(os.path.join(HERE, "ksyst_weight_Z.json"), "w", encoding="utf-8", newline="\n"),
              indent=1, ensure_ascii=False)
    print("wrote ksyst_weight_Z.json  dchi2 " + " ".join("%s %+.2f" % (k, v) for k, v in out["dchi2"].items()), flush=True)


if __name__ == "__main__":
    main()
