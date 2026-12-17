# -*- coding: utf-8 -*-
"""How far the Z model's per-cell window mean moves when the weight moves by a hundred per cent.

The twelve-parameter fit whitens the window's four numbers with the data's Poisson noise, the template's
counting noise and the template's moment variances -- and nothing for the model's own per-cell normalisation
and moment prediction.  jpsi_wt_sens.py measured that slack on J/psi: a hundred-per-cent reweighting moves
the per-cell window mean by at most 1.42 MeV, while the fit's quoted sigma for that row is 0.09 to 0.44 MeV.
This is the same measurement on Z, with the three perturbations the f-consistency probe used
(|y| proxy above 0.8 weighted up fifty per cent, and (p_soft/30)^2 and its inverse).

Known answers, written before the run:
  Z1  the baseline (no weight) reproduces the window mean of kbackend_theta0.json to 1e-9 relative --
      same pool, same stride rule, same seed;
  Z2  the largest per-cell window-mean shift is under 5 MeV (the fit's own mean-row sigma is 3.2 to 4.6 MeV,
      so a shift of that size is the scale of the model-side slack, not a correction);
  Z3  the window fraction fw moves by less than 3 per cent relative and the variance by less than 25 per cent.

usage:  python -B z_wt_sens.py [stride]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_background_layer"))
import kbackend as KB   # noqa: E402
import bg_layer as BL   # noqa: E402


def main():
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    z, j, wj = BL.pools()
    pt_soft = np.minimum(z["pt"][: z["n"]], z["pt"][z["n"]:]).astype(np.float64)
    y_proxy = 0.5 * (z["eta"][: z["n"]].astype(np.float64) + z["eta"][z["n"]:].astype(np.float64))
    variants = {"baseline (no weight)": None,
                "forward weighted up 50 per cent": 1.0 + 0.5 * (np.abs(y_proxy) > 0.8),
                "p_soft weighted up as (p/30)^2": (pt_soft / 30.0) ** 2,
                "p_soft weighted down as (p/30)^-2": (pt_soft / 30.0) ** -2}
    out = {"stride": stride, "n_pairs": int(z["n"]), "variants": {}}
    mom = {}
    for name, wv in variants.items():
        t0 = time.time()
        sums, meta = KB.model_cell_sums("Z", z, None, None, stride=stride,
                                        w_override=None if wv is None else wv.astype(np.float64))
        mom[name] = KB.moments(sums, "Z")
        out["variants"][name] = {"seconds": round(time.time() - t0, 1),
                                 "used": int(meta["n_pairs_used"]),
                                 "moments": {str(c): {k: float(v) for k, v in d.items()}
                                             for c, d in mom[name].items()}}
        print("%-34s %5.1f s, %d pairs" % (name, time.time() - t0, meta["n_pairs_used"]), flush=True)
    t0m = json.load(open(os.path.join(HERE, "kbackend_theta0.json"), encoding="utf-8"))["cells"]["Z"]["moments"]
    base = mom["baseline (no weight)"]
    d0 = max(abs(base[int(c)]["mean"] - t0m[str(c)]["mean"]) / abs(t0m[str(c)]["mean"])
             for c in base if base[int(c)]["n"] > 0)
    out["Z1_baseline_against_theta0"] = float(d0)
    print("Z1 baseline against kbackend_theta0: %.3e (line 1e-9)" % d0, flush=True)
    names = [n for n in variants if not n.startswith("baseline")]
    print("cell | baseline mean (GeV) | d(mean) MeV: fwd+50%% ; p^2 ; p^-2 | var ratio (same order) | fw rel (same order)")
    worst_m = worst_v = worst_f = 0.0
    for c in sorted(base):
        if base[c]["n"] <= 0:
            continue
        dms, dvs, dfs = [], [], []
        for name in names:
            dm = (mom[name][c]["mean"] - base[c]["mean"]) * 1000.0
            dv = mom[name][c]["var"] / base[c]["var"] - 1.0
            df = mom[name][c]["fw"] / base[c]["fw"] - 1.0
            worst_m = max(worst_m, abs(dm))
            worst_v = max(worst_v, abs(dv))
            worst_f = max(worst_f, abs(df))
            dms.append(dm)
            dvs.append(dv)
            dfs.append(df)
        print(" %3d | %10.5f | %+7.2f %+7.2f %+7.2f | %+8.4f %+8.4f %+8.4f | %+8.5f %+8.5f %+8.5f"
              % (c, base[c]["mean"], dms[0], dms[1], dms[2], dvs[0], dvs[1], dvs[2],
                 dfs[0], dfs[1], dfs[2]), flush=True)
    out["Z2_worst_abs_mean_shift_MeV"] = float(worst_m)
    out["Z3_worst_var_ratio_minus_one"] = float(worst_v)
    out["Z3_worst_fw_rel"] = float(worst_f)
    print("Z2 worst |d mean| %.2f MeV (line 5); Z3 worst |var ratio - 1| %.3f (line 0.25), "
          "worst |fw - 1| %.4f (line 0.03)" % (worst_m, worst_v, worst_f), flush=True)
    p = os.path.join(HERE, "z_wt_sens.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
