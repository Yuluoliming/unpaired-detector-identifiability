# -*- coding: utf-8 -*-
"""What the J/psi model's missing low-mass tail does to the twelve numbers.

kcore2.json holds, per cell, the core-window mean minus the wide-window mean for the data and for the model.  A
low-mass tail pulls the wide-window mean below the core-window mean, so the difference of the two differences is
the tail the model does not have:

    Delta_c = (data_core - data_wide) - (model_core - model_wide)      2.5 to 6.8 MeV

If the kernel's tail were As large as the data's, the model's wide-window mean would rise by Delta_c.  In the
likelihood, with the data fixed, that is the same statement as lowering the data's window mean by Delta_c.  The
script refits the adopted 44-parameter solution in both directions (the physical one, 'model_tail_added' =
data mean minus Delta_c, and its mirror), so the SIZE of the response does not depend on the sign convention.

Predictions, written before this run:
  T1  the baseline refit reproduces data_fit_floor_J_jpg2full.json's chi2_sol to 1e-4 (fit2, whitening frozen at
      the stage-1 solution, which is how kfloor.py made that file);
  T2  the twelve parameters move by less than 0.5 sigma: the mean-row misfit is absorbed by the per-cell yields
      and the tail amplitude N_c, not by the shape parameters;
  T3  if anything moves more than 0.5 sigma, it is a_g0, a_g1 or eps.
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

FIT = "data_fit_floor_J_jpg2full.json"


def main():
    os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
    import kfit as KF
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    recs = KF.layer_arrays()["J"]
    base, der, S = KF.model("J")
    data = KF.data_four("J")
    for c, r in zip(KF.CELLS["J"], recs):
        data[c]["dc"] = r["dc"]
    blob = json.load(open(os.path.join(HERE, FIT), encoding="utf-8"))
    par0 = np.array(blob["par"])
    sig = np.array(blob["sigma_sol"])[:12]
    theta0, Lr0, per0 = KF.unpack(par0, "J")
    cells = KF.CELLS["J"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(cells, recs)}

    def shifted(delta_MeV):
        out = {}
        for c in cells:
            out[c] = {"n_tot": data[c]["n_tot"], "mom": np.array(data[c]["mom"], dtype=float),
                      "dc": data[c]["dc"]}
            out[c]["mom"][0] -= delta_MeV.get(c, 0.0) * 1e-3
        return out

    r0 = KF.fit2(par0, "J", recs, shifted({}), base, der, S, N_m0, iters=60, tol=1e-8)
    print("baseline chi2_sol %.6f ndf %d iters %d (record %.6f)" %
          (r0["chi2_sol"], r0["ndf"], r0["iters"], blob["chi2_sol"]), flush=True)

    core = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))["cells"]
    delta = {}
    for c in cells:
        k = str(c)
        delta[c] = 1e3 * ((core[k]["data_core"] - core[k]["data_wide"])
                          - (core[k]["model_core"] - core[k]["model_wide"]))
        print("cell %-2s ipt %d Delta %+6.2f MeV" % (c, core[k]["ipt"], delta[c]), flush=True)

    out = {"note": "model_tail_added = data window mean lowered by Delta_c (the model mean raised by Delta_c)",
           "baseline_chi2_sol": float(r0["chi2_sol"]), "record_chi2_sol": float(blob["chi2_sol"]),
           "baseline_iters": int(r0["iters"]), "ndf": int(r0["ndf"]),
           "delta_MeV": {str(c): delta[c] for c in cells}, "runs": {}}
    for tag, sign in (("model_tail_added", +1.0), ("mirror", -1.0)):
        d = {c: sign * delta[c] for c in cells}
        r = KF.fit2(par0, "J", recs, shifted(d), base, der, S, N_m0, iters=60, tol=1e-8)
        dpar = np.array(r["par"][:12]) - theta0
        move = dpar / sig
        reld = np.sqrt(np.diag(r["cov_sol"]))[:12] / sig
        out["runs"][tag] = {"chi2_sol": float(r["chi2_sol"]), "iters": int(r["iters"]),
                            "delta_theta": dpar.tolist(), "move_over_sigma": move.tolist(),
                            "sigma_ratio": reld.tolist()}
        print(tag, "chi2_sol %.3f dchi2 %+8.3f max|move| %.3f" %
              (r["chi2_sol"], r["chi2_sol"] - r0["chi2_sol"], np.abs(move).max()), flush=True)
        for k, nm in enumerate(KF.NAMES):
            print("   %-9s %+8.3f sigma   sigma ratio %.3f" % (nm, move[k], reld[k]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kwin_tail.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kwin_tail.json", flush=True)


if __name__ == "__main__":
    main()
