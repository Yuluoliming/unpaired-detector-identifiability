# -*- coding: utf-8 -*-
"""Refit the twelve J/psi parameters with BOTH sides of the model on the JPG2 pool: theta = 0 from the full pool
and the derivative table from the subset pass (kv5theta_jpg2.py).

krefit_jpg2.py did the first half and reused the cached pool's derivatives, which was written into its docstring as
the shortcut.  This script removes it.  The assembled input is ktheta_v5_J_jpg2full.json: theta = 0 is
kpool_v5.json's jpg2_all (250 files, stride 1), the d table is ktheta_v5_J_jpg2_d.json's (26719768-row subset, every
second kept row, stride 4 inside the subset).

Predictions, written before the run:
  D1  the twelve parameters move by at most 0.10 sigma against krefit_jpg2.py's solution (which used the cached
      derivatives and the same theta = 0), because kpool_v5 measured the pool's moments to 0.11 MeV and the
      derivatives are sensitivities;
  D2  chi2_sol stays within 0.5 of 424.650 on 336 rows.

usage: python -B krefit_jpg2d.py   (GPU, one fit).  Writes data_fit_floor_J_jpg2d.json.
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


DER_IN = os.environ.get("K5_DER", "ktheta_v5_J_jpg2_d.json")
TAG = os.environ.get("K5_TAG", "d")


def main():
    pol = json.load(open(os.path.join(HERE, "kpool_v5.json"), encoding="utf-8"))
    der = json.load(open(os.path.join(HERE, DER_IN), encoding="utf-8"))
    theta0 = {}
    for c, row in pol["cells"].items():
        theta0[c] = {k: float(row["jpg2_all"][k]) for k in ("fw", "n", "mean", "var", "charge")}
    out = {"res": "J", "step_fraction": der["step_fraction"], "stride_der": der["stride_der"],
           "priors": der["priors"], "theta0": theta0,
           "theta0_source": "kpool_v5.json cells[c].jpg2_all (250 JPG2 files, stride 1, fifth-version weights)",
           "d": der["d"], "h": der["h"], "test_theta": der["test_theta"],
           "derivative_source": "%s d (JPG2 pool subset, first_row %d, stride 4)" % (DER_IN, der.get("first_row", 0)),
           "L2_abs_error": der["L2_abs_error"], "L3_step_ratio_median": der["L3_step_ratio_median"]}
    path = os.path.join(HERE, "ktheta_v5_J_jpg2full_%s.json" % TAG)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path, flush=True)

    os.environ["KF_J_MODEL"] = path
    import kfit as KF

    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    res = "J"
    recs = KF.layer_arrays()[res]
    base, der_t, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    par0 = KF.start(res, recs, data, base, sigma=0.0)
    o = KF.fit2(par0, res, recs, data, base, der_t, S, N_m0, iters=80, tol=1e-2)
    print("chi2_sol %.3f ndf %d ratio %.3f iters %d" % (o["chi2_sol"], o["ndf"], o["chi2_sol"] / o["ndf"], o["iters"]),
          flush=True)

    prev = json.load(open(os.path.join(HERE, "data_fit_floor_J_jpg2.json"), encoding="utf-8"))
    prevpar = np.array(prev["par"])
    prevsig = np.array(prev["sigma_sol"])
    old = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    oldpar = np.array(old["par"])
    sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))
    print("\n%-9s %13s %10s %13s %10s %9s" % ("param", "cached-d", "sigma", "jpg2-d", "sigma", "shift/sig"))
    rows = []
    for k in range(12):
        d = o["par"][k] - prevpar[k]
        print("%-9s %13.6g %10.3g %13.6g %10.3g %+9.3f" % (KF.NAMES[k], prevpar[k], prevsig[k], o["par"][k], sig[k],
                                                           d / max(prevsig[k], 1e-30)), flush=True)
        rows.append({"name": KF.NAMES[k], "cached_d_par": float(prevpar[k]), "cached_d_sigma": float(prevsig[k]),
                     "jpg2_d_par": float(o["par"][k]), "jpg2_d_sigma": float(sig[k]),
                     "shift_over_sigma": float(d / max(prevsig[k], 1e-30)),
                     "shift_vs_v5": float((o["par"][k] - oldpar[k]) / max(prevsig[k], 1e-30))})
    res_out = {"res": res, "theta0_source": out["theta0_source"], "derivative_source": out["derivative_source"],
               "chi2_sol": o["chi2_sol"], "ndf": o["ndf"], "iters": o["iters"], "cached_d_chi2_sol": prev["chi2_sol"],
               "par": o["par"].tolist(), "sigma_sol": sig.tolist(), "names": KF.NAMES, "rows": rows,
               "cov_sol": o["cov_sol"].tolist()}
    json.dump(res_out, open(os.path.join(HERE, "data_fit_floor_J_jpg2%s.json" % ("" if TAG == "d" else TAG)),
                            "w", encoding="utf-8"), indent=1)
    print("wrote data_fit_floor_J_jpg2%s.json" % ("" if TAG == "d" else TAG), flush=True)


if __name__ == "__main__":
    main()
