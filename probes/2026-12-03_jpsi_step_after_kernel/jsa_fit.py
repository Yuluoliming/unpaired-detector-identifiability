# -*- coding: utf-8 -*-
"""Step 5: the measured (b) - (a) shifts as theta-independent offsets in the J/psi model's window moments, refit of the
J/psi block (as kv5_fit.py / ksyst_weight.py do).  Probe level; numbers not to be quoted.
Baseline = the adopted J/psi block: data_fit_floor_J_jpg2full.json, derivative table ktheta_v5_J_jpg2full_full.json,
mean floor 2.67 MeV.  Known answer (written before): the unshifted refit reproduces chi2_sol 440.209 to 0.01 and every
parameter to 0.01 sigma.  Variants: mean+variance only (the request), and all four numbers (fw, mean, var, charge),
for W1 and W2.  Entry = (parameter shift) / (baseline statistical error).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-29_fit_library")
sys.path.insert(0, FIT)
os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
import kfit as K

RES = "J"
K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "jsa_real.json")
J = json.load(open(src, encoding="utf-8"))["moments"]


def offsets(wtag):
    a, b = J["a"], J["b_" + wtag]
    return {int(c): {"dmean": b[c]["mean"] - a[c]["mean"], "dvar": b[c]["var"] / a[c]["var"] - 1.0,
                     "dfw": b[c]["fw"] / a[c]["fw"] - 1.0, "dq": b[c]["q"] - a[c]["q"]} for c in a}


mm0 = K.model_moments


def make(off, use_fw_q):
    def f(theta, res, base, der, S_):
        fw, mean, var, chg, m = mm0(theta, res, base, der, S_)
        if res == RES:
            for c, o in off.items():
                mean[c] = mean[c] + o["dmean"]
                var[c] = var[c] * (1.0 + o["dvar"])
                if use_fw_q:
                    fw[c] = fw[c] * (1.0 + o["dfw"])
                    chg[c] = chg[c] + o["dq"]
        return fw, mean, var, chg, m
    return f


def main():
    recs = K.layer_arrays()[RES]
    base, der, Sd = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(FIT, "data_fit_floor_J_jpg2full.json"), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    sig0 = np.array(bl["sigma_sol"], float)[:12]
    out = {"names": K.NAMES, "sigma0": sig0.tolist(), "baseline_chi2": bl["chi2_sol"], "rows": {}}
    runs = [("reproduce", None, False)]
    for w in ("W1", "W2"):
        runs.append(("mean_var_" + w, offsets(w), False))
        runs.append(("all_four_" + w, offsets(w), True))
    for tag, off, four in runs:
        K.model_moments = mm0 if off is None else make(off, four)
        try:
            o = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=60, tol=1e-3)
        finally:
            K.model_moments = mm0
        e = (o["par"][:12] - par0[:12]) / sig0
        out["rows"][tag] = {"chi2": float(o["chi2_sol"]), "iters": int(o["iters"]), "entry_stat": e.tolist(),
                            "max_abs": float(np.abs(e).max())}
        print("%-16s chi2 %.3f  " % (tag, o["chi2_sol"]) + " ".join("%+.2f" % x for x in e), flush=True)
    out["names"] = list(K.NAMES)
    json.dump(out, open(os.path.join(HERE, "jsa_fit.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
