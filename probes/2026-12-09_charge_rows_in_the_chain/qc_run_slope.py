# -*- coding: utf-8 -*-
"""World Q3 of the charge-row probe once more, with a steeper charge-dependent efficiency.  PROBE, closed world, GPU.

Why.  NOTE.md of this folder extrapolates one world: with eff(mu+) = 1 + 0.01 x 20 GeV / pT (a slope of the efficiency
ratio in 1/pT of 0.2 GeV) the charge rows read a common d of +1.412e-4 and their chi2 at the noise-free centre is 4.58
on 116 rows.  If the fake is linear in the slope and the chi2 quadratic, a fake at the line of d (1e-3) needs a slope of
1.4 GeV and would add about 224 to that chi2, and the excess reaches three times the chi2's noise (15.2) at a slope
of 0.63 GeV.  That sentence was not run.  This script runs it: the same world, the same driver (qc_run.py is imported
unchanged; only its constant EFF and its output folder are replaced), amplitudes 0.07 (slope 1.4 GeV) and 0.0315
(slope 0.63 GeV).

Written before the run (2026-12-09; probabilities)
  PS1 (0.75) amplitude 0.07: the faked common d is between 8.4e-4 and 11.4e-4 (7 x 1.412e-4 = 9.9e-4 within 15 %).
  PS2 (0.70) amplitude 0.07: the charge rows' chi2 at the noise-free centre is between 150 and 300.
  PS3 (0.70) amplitude 0.07: in each of the 3 noisy copies the charge rows' chi2 is above 162 (116 + 3 x 15.2).
  PS4 (0.60) amplitude 0.0315: the chi2 at the noise-free centre is between 30 and 65 (extrapolation: 45.4).
  PS5 (0.60) amplitude 0.07: scale, K and L of every eta bin stay within 0.3 posterior errors of the world without
             the charge rows (the fake goes into d and not into the mass readings).

usage: QC_EFF=0.07 python -B qc_run_slope.py     -> slope_0.07/qc_run.json, slope_0.07/qc_run_slope.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AMP = float(os.environ.get("QC_EFF", "0.07"))
OUT = os.path.join(HERE, "slope_%g" % AMP)
os.makedirs(OUT, exist_ok=True)
sys.argv = [sys.argv[0], "--worlds", "Q3", "--skip-kq3"] + (["--smoke", "--nrep", "1"] if os.environ.get("NC_SMOKE") == "1" else [])
sys.path.insert(0, HERE)
import qc_run as Q  # noqa: E402

Q.EFF = AMP
Q.HERE = OUT
Q.main()
R = json.load(open(os.path.join(OUT, "qc_run%s.json" % Q.TAG), encoding="utf-8"))["worlds"]["Q3"]
a, b = R["without"], R["with"]
chi_c = float(b["chi2"][2][0])
chi_r = [float(r["chi2"][2][0]) for r in b["replicas"]]
mv = (np.array(b["centre"][:24]) - np.array(a["centre"][:24])) / np.array(a["sd_post"][:24])
out = {"label": "probe, closed world; nothing here is a result", "amplitude": AMP, "slope_GeV": 20.0 * AMP, "charge_rows": R["charge_rows"],
       "faked_common_d": b["centre"][32], "posterior_error": b["sd_post"][32], "faked_O_per_eta_bin": b["centre"][24:32],
       "chi2_charge_rows_at_the_centre": chi_c, "chi2_charge_rows_of_the_noisy_copies": chi_r,
       "chi2_mass_rows_at_the_centre_with": b["chi2"][:2], "chi2_mass_rows_at_the_centre_without": a["chi2"][:2],
       "largest_move_of_scale_K_L_in_posterior_errors": float(np.abs(mv).max()),
       "linear_extrapolation_from_0.01": {"faked_common_d": 1.4117354733028138e-4 * AMP / 0.01, "chi2": 4.58 * (AMP / 0.01) ** 2}}
T = out["tests"] = {}
if abs(AMP - 0.07) < 1e-9:
    T["PS1"] = {"faked_common_d": out["faked_common_d"], "hit": bool(8.4e-4 <= out["faked_common_d"] <= 11.4e-4)}
    T["PS2"] = {"chi2": chi_c, "hit": bool(150.0 <= chi_c <= 300.0)}
    T["PS3"] = {"chi2_of_the_copies": chi_r, "hit": bool(len(chi_r) > 0 and min(chi_r) > 162.0)}
    T["PS5"] = {"largest_move": out["largest_move_of_scale_K_L_in_posterior_errors"], "hit": bool(out["largest_move_of_scale_K_L_in_posterior_errors"] < 0.3)}
if abs(AMP - 0.0315) < 1e-9:
    T["PS4"] = {"chi2": chi_c, "hit": bool(30.0 <= chi_c <= 65.0)}
json.dump(out, open(os.path.join(OUT, "qc_run_slope%s.json" % Q.TAG), "w", encoding="utf-8"), indent=1)
print("slope %.2f GeV: faked common d %.4e (+- %.2e) ; charge rows chi2 at the centre %.1f, copies %s ; largest move of scale, K, L %.3f"
      % (20.0 * AMP, out["faked_common_d"], out["posterior_error"], chi_c, " ".join("%.1f" % v for v in chi_r), out["largest_move_of_scale_K_L_in_posterior_errors"]), flush=True)
print("tests: " + json.dumps(T), flush=True)
