# -*- coding: utf-8 -*-
"""Which way does a low-mass tail move the J/psi model's window mean, and does the data want it?

kwin_tail.py measured Delta_c = (data core - data wide) - (model core - model wide), 2.5 to 6.8 MeV, and refitted
with the data's window mean LOWERED by Delta_c, calling that 'model_tail_added'.  A low-mass tail added to the
model at a fixed core LOWERS the model's wide-window mean; with the data fixed that is the data's mean RAISED by
Delta_c, which is the run kwin_tail.py called 'mirror'.  This script uses one signed amplitude t:

    data window mean  ->  data window mean + t * Delta_c         (t > 0: the model is given t times the missing tail)

so t = +1 is kwin_tail's 'mirror' and t = -1 its 'model_tail_added'.  Nothing else differs from kwin_tail.py
(same adopted solution, fit2, mean floor, N_m0, derivative table).

Second question: Delta_c = mean(Delta) + (Delta_c - mean(Delta)).  A shift common to the eight cells is what the
two a's exist to absorb; the cell-to-cell part is not.  Two variants at t = +1: 'flat' (every cell shifted by
the mean) and 'pattern' (Delta_c minus the mean).

Known answers (regression against kwin_tail.json):
  KA1  t = +1 reproduces the 'mirror' chi2_sol 427.8695 to 1e-3;
  KA2  t = -1 reproduces the 'model_tail_added' chi2_sol 459.6964 to 1e-3.

Predictions, written before the run (the parabola through chi2 at t = -1, 0, +1 has its minimum at t = +2.24,
17.8 below the baseline):
  S1  chi2_sol(t) has its minimum at t between 1.5 and 3.0                                   (probability 0.7);
  S2  the minimum is 14 to 21 below the baseline                                            (0.6);
  S3  a_g0 and a_g1 move linearly in t, -2.6 sigma per unit to 10 per cent up to t = 3      (0.8);
  V1  'flat' changes chi2_sol by less than 3 and moves the two a's by 85 to 115 per cent of the t = +1 run (0.6);
  V2  'pattern' lowers chi2_sol by 8.4 to 16.4 and moves the two a's by less than 0.6 sigma  (0.6).
"""
import json
import os
import sys
import time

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
TS = (-1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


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
    theta0 = KF.unpack(par0, "J")[0]
    cells = KF.CELLS["J"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(cells, recs)}
    core = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))["cells"]
    delta = {c: 1e3 * ((core[str(c)]["data_core"] - core[str(c)]["data_wide"])
                       - (core[str(c)]["model_core"] - core[str(c)]["model_wide"])) for c in cells}
    ipt = {c: int(core[str(c)]["ipt"]) for c in cells}
    mean_delta = float(np.mean([delta[c] for c in cells]))

    def run(shift_MeV):
        d = {}
        for c in cells:
            d[c] = {"n_tot": data[c]["n_tot"], "mom": np.array(data[c]["mom"], dtype=float), "dc": data[c]["dc"]}
            d[c]["mom"][0] += shift_MeV.get(c, 0.0) * 1e-3
        t0 = time.time()
        r = KF.fit2(par0, "J", recs, d, base, der, S, N_m0, iters=60, tol=1e-8)
        move = (np.array(r["par"][:12]) - theta0) / sig
        return {"chi2_sol": float(r["chi2_sol"]), "iters": int(r["iters"]), "move_over_sigma": move.tolist(),
                "seconds": time.time() - t0}

    r0 = run({})
    print("baseline chi2_sol %.4f  (%.1f s)" % (r0["chi2_sol"], r0["seconds"]), flush=True)
    out = {"sign": "t > 0: data window mean raised by t * Delta_c = the model given t times the missing tail",
           "delta_MeV": {str(c): delta[c] for c in cells}, "ipt": {str(c): ipt[c] for c in cells},
           "mean_delta_MeV": mean_delta, "baseline_chi2_sol": r0["chi2_sol"], "names": list(KF.NAMES),
           "scan": {}, "variants": {}}
    for t in TS:
        r = run({c: t * delta[c] for c in cells})
        r["dchi2"] = r["chi2_sol"] - r0["chi2_sol"]
        out["scan"]["%g" % t] = r
        print("t %+4.1f  chi2_sol %.3f  dchi2 %+8.3f  a_g0 %+6.2f  kappa_g0 %+6.2f  a_g1 %+6.2f  kappa_g1 %+6.2f"
              % (t, r["chi2_sol"], r["dchi2"], r["move_over_sigma"][0], r["move_over_sigma"][1],
                 r["move_over_sigma"][6], r["move_over_sigma"][7]), flush=True)
    for tag, sh in (("flat", {c: mean_delta for c in cells}),
                    ("pattern", {c: delta[c] - mean_delta for c in cells}),
                    ("pattern_x2", {c: 2.0 * (delta[c] - mean_delta) for c in cells})):
        r = run(sh)
        r["dchi2"] = r["chi2_sol"] - r0["chi2_sol"]
        out["variants"][tag] = r
        print("%-10s chi2_sol %.3f  dchi2 %+8.3f  a_g0 %+6.2f  kappa_g0 %+6.2f  a_g1 %+6.2f  kappa_g1 %+6.2f"
              % (tag, r["chi2_sol"], r["dchi2"], r["move_over_sigma"][0], r["move_over_sigma"][1],
                 r["move_over_sigma"][6], r["move_over_sigma"][7]), flush=True)
    ref = json.load(open(os.path.join(HERE, "kwin_tail.json"), encoding="utf-8"))["runs"]
    out["known_answers"] = {
        "KA1_abs": abs(out["scan"]["1"]["chi2_sol"] - ref["mirror"]["chi2_sol"]),
        "KA2_abs": abs(out["scan"]["-1"]["chi2_sol"] - ref["model_tail_added"]["chi2_sol"]), "line": 1e-3}
    print(json.dumps(out["known_answers"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kwin_tail_scan.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kwin_tail_scan.json", flush=True)


if __name__ == "__main__":
    main()
