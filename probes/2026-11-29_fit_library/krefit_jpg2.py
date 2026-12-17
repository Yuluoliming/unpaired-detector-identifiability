# -*- coding: utf-8 -*-
"""Sandbox: refit the twelve J/psi parameters with the model pool's theta = 0 moments taken from the JPG2 gun pool.

kpool_v5.py measured, with the fifth-version weights, what the pool swap does to the model's window moments: the
mean moves by at most 0.112 MeV and the variance by at most 0.44 percent, against a halves noise floor of 0.034 MeV
and 0.36 percent.  Small, but the J/psi fit's mass parameters have errors of order 0.1 MeV, so the question is
whether the twelve parameters move.  This script answers it by refitting on the same data with only theta = 0
replaced: the derivative table stays the one compiled on the cached pool (ktheta_v5_J.json), because the two pools
hold nearly the same generator rows and the derivatives are sensitivities, not samples.  That shortcut is the one
thing this script does not test, and it is written here so it is not forgotten.

usage: python -B krefit_jpg2.py   (writes data_fit_floor_J_jpg2.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")


def main():
    pol = json.load(open(os.path.join(HERE, "kpool_v5.json"), encoding="utf-8"))
    ref = json.load(open(os.path.join(HERE, "ktheta_v5_J.json"), encoding="utf-8"))
    jpg2 = {}
    for c, row in pol["cells"].items():
        jpg2[c] = {k: float(row["jpg2_all"][k]) for k in ("fw", "n", "mean", "var", "charge")}
    out = dict(ref)
    out["theta0"] = jpg2
    out["theta0_source"] = "kpool_v5.json cells[c].jpg2_all (250 JPG2 files, stride 1, fifth-version weights)"
    out["derivative_source"] = "ktheta_v5_J.json d (cached pool): not recomputed on the JPG2 pool"
    path = os.path.join(HERE, "ktheta_v5_J_jpg2.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path, flush=True)

    os.environ["KF_J_MODEL"] = path
    import kfit as KF

    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    res = "J"
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    par0 = KF.start(res, recs, data, base, sigma=0.0)
    o = KF.fit2(par0, res, recs, data, base, der, S, N_m0, iters=80, tol=1e-2)
    print("chi2_sol %.3f ndf %d ratio %.3f iters %d" % (o["chi2_sol"], o["ndf"], o["chi2_sol"] / o["ndf"],
                                                        o["iters"]), flush=True)

    old = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    oldpar = np.array(old["par"])
    oldsig = np.array(old["sigma_sol"])
    sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))
    print("\n%-9s %12s %10s %12s %10s %8s" % ("param", "cached pool", "sigma", "JPG2 pool", "sigma", "shift/sig"))
    rows = []
    for k in range(12):
        d = o["par"][k] - oldpar[k]
        print("%-9s %12.6g %10.3g %12.6g %10.3g %+8.3f" % (KF.NAMES[k], oldpar[k], oldsig[k], o["par"][k],
                                                           sig[k], d / max(oldsig[k], 1e-30)), flush=True)
        rows.append({"name": KF.NAMES[k], "cached_par": float(oldpar[k]), "cached_sigma": float(oldsig[k]),
                     "jpg2_par": float(o["par"][k]), "jpg2_sigma": float(sig[k]),
                     "shift_over_cached_sigma": float(d / max(oldsig[k], 1e-30))})
    res_out = {"res": res, "theta0_source": out["theta0_source"], "derivative_source": out["derivative_source"],
               "chi2_sol": o["chi2_sol"], "ndf": o["ndf"], "iters": o["iters"],
               "cached_chi2_sol": old["chi2_sol"], "par": o["par"].tolist(), "sigma_sol": sig.tolist(),
               "names": KF.NAMES, "rows": rows, "cov_sol": o["cov_sol"].tolist()}
    json.dump(res_out, open(os.path.join(HERE, "data_fit_floor_J_jpg2.json"), "w", encoding="utf-8"), indent=1)
    print("wrote data_fit_floor_J_jpg2.json")


if __name__ == "__main__":
    main()
