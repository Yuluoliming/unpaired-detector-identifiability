# -*- coding: utf-8 -*-
"""Closed worlds with the charge rows under the proposed prior of the phi-average of O (dp_prior.py).  PROBE.

Label: probe, closed worlds; my check (Fable), no second implementation; probe seeds; nothing here is a result.  No
data file with a charge-signed quantity is opened (qc_data_z.npz holds effective counts and the mean of q^2 only).
The prior is a proposal; the main configuration is not changed by this probe.

What is run.  qc_run.py of 2026-12-09 unchanged (same truths, same blocks, same pools, same probe seeds), with the
solver of 2026-12-10 (sb_solve.install_gn) and with sp_prior.install wrapped so that ns_step2.prior is dp_prior.wide_d.
Noise-free centres only (no noisy copies): the question is what the prior does to the centre and to the posterior.
  Q1  a common d of 1e-3 in O
  Q2  d = +1e-3 for |eta| < 1.2 and -1e-3 above (the common d is zero)
  Q3  an efficiency of mu+ times 1 + 0.0315 x 20 GeV / pT(mu+) that the model does not have (the slope 0.63 GeV)
References under the present prior: qc_run.json of 2026-12-09 (Q1, Q2; old solver, whose end points the new solver
reproduces, sb_run) and 2026-12-10_charge_efficiency_shapes/slope_0.0315/qc_run.json (Q3; new solver).

Known answer (written 2026-12-10 before any run):
  KR1  DP_OFF=1 (this wrapper without the new prior), world Q1: the 33 readings at the centre, without and with the
       charge rows, equal the stored ones within 1e-6 posterior errors, provided no solve walks the five-failed
       branch before its last iteration.
Predictions (written 2026-12-10 before any run; probability):
  PD2 (0.7)  Q1 with the charge rows: the common d comes back at 0.975 to 1.000 of the injected 1e-3 (my arithmetic
             0.989; present prior 0.885).
  PD3 (0.7)  the posterior error of the common d with the charge rows is between 1.00e-4 and 1.06e-4 (present prior
             0.974e-4; the charge rows alone about 1.03e-4).
  PD4 (0.7)  Q2: without the charge rows the common d is read between -1.00e-3 and -0.90e-3 (truth 0; by hand
             -0.98e-3: the level goes where the prior is cheap, now the 2e-2 of |eta| >= 1.2; present prior
             -0.86e-3); with them it is within 1.5 posterior errors of 0.
  PD5 (0.6)  in the three worlds the 24 readings of scale, K and L at the centre with the charge rows differ from
             those under the present prior by less than 0.1 posterior errors.
  PD6 (0.6)  Q3: the faked common d grows from 4.39e-4 to between 4.8e-4 and 5.1e-4 (less shrinkage: 4.39 / 0.885 =
             4.96) and the charge rows' chi2 at the centre stays within 10 percent of 43.7.

Variant "_x2" (DP_LEVEL_FACTOR=2 DP_VARIANT=_x2; dp_prior.py says why).  Predictions written 2026-12-10 after the run
of the proposal and before the variant was run; they are judged by hand from dp_run_x2.json (the PD lines printed by
this script are those of the proposal and do not apply to the variant):
  PV1 (0.8)  Q1 with the charge rows: the injected common d comes back at 0.994 to 0.999 (arithmetic 0.997).
  PV2 (0.7)  the posterior error of the common d with the charge rows: 1.105e-4 to 1.125e-4.
  PV3 (0.7)  Q2 with the charge rows: the common d within 0.5 posterior errors of zero.
  PV4 (0.6)  Q3: the faked common d between 5.07e-4 and 5.20e-4; the charge rows' chi2 within 10 percent of 43.7.
  PV5 (0.6)  Q1 WITHOUT the charge rows: the common d comes back at 0.38 to 0.52 of the injected value, with a
             posterior error of 1.40e-3 to 1.55e-3.  This tests a reading of the first run: the mass rows alone
             carry a little of the common d (about 2.2e-3), which is why the proposal recovered 17.8 percent there.
  PV6 (0.6)  scale, K, L at the centre with the charge rows differ from those under the present prior by less than
             0.1 posterior errors in the three worlds.
Variant "_x2lev" (DP_LEVEL_FACTOR=2 DP_STEPS=old DP_VARIANT=_x2lev: the levels of "_x2", the steps left as they are;
dp_prior.py says why).  Predictions written 2026-12-10 before it was run, judged by hand from dp_run_x2lev.json:
  PW1 (0.8)  Q1 with the charge rows: the injected common d comes back at 0.994 to 0.999.
  PW2 (0.6)  the posterior error of the common d with the charge rows is between 1.00e-4 and 1.11e-4.
  PW3 (0.6)  the posterior error of d in the two outermost eta bins, with the charge rows, is below 2.5e-4
             (present prior 1.78e-4; "_x2" 3.25e-4).
  PW4 (0.6)  Q3: the faked common d between 4.9e-4 and 5.2e-4; the charge rows' chi2 within 10 percent of 43.7.
  PW5 (0.6)  scale, K, L at the centre with the charge rows differ from those under the present prior by less than
             0.03 posterior errors in the three worlds ("_x2": 0.057 in Q2).
usage: [NC_SMOKE=1] [DP_CPU=1] [DP_OFF=1] [DP_WORLDS=Q1,Q2,Q3] [DP_LEVEL_FACTOR=2 [DP_STEPS=old] DP_VARIANT=_x2|_x2lev] python -B dp_run.py
       -> new/qc_run<_smoke>.json (or off/...), dp_run<_off><_smoke>.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
OFF_ = os.environ.get("DP_OFF") == "1"
SMOKE_ = os.environ.get("NC_SMOKE") == "1"
WORLDS = os.environ.get("DP_WORLDS", "Q1" if OFF_ else "Q1,Q2,Q3")
SLOPE = 0.0315
VAR = os.environ.get("DP_VARIANT", "")
OUT = os.path.join(HERE, "off" if OFF_ else "new" + VAR)
os.makedirs(OUT, exist_ok=True)
sys.argv = [sys.argv[0], "--worlds", WORLDS, "--skip-kq3", "--nrep", "0"] + (["--smoke"] if SMOKE_ else []) + (["--cpu"] if os.environ.get("DP_CPU") == "1" else [])
sys.path.insert(0, QC)
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))
sys.path.insert(0, HERE)
import qc_run as Q  # noqa: E402
import sb_solve as SB  # noqa: E402
import dp_prior as DP  # noqa: E402

VW = Q.VW
assert DP.SP is Q.SP, "two copies of sp_prior"


def install(kind="wide"):
    return DP.install(on=not OFF_)


def load(path, world):
    return json.load(open(path, encoding="utf-8"))["worlds"][world]


def main():
    Q.SP.install = install
    Q.EFF, Q.HERE = SLOPE, OUT
    SB.install_gn(VW)
    Q.main()
    recs, SB.RECORDS[:] = list(SB.RECORDS), []
    early = [k for k, r in enumerate(recs) if any(i["all_five_trials_failed"] for i in r["iterations"][:-1])]
    ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
    new = json.load(open(os.path.join(OUT, "qc_run%s.json" % Q.TAG), encoding="utf-8"))["worlds"]
    ref_q = os.path.join(QC, "qc_run%s.json" % Q.TAG)
    ref_s = os.path.join(PROBES, "2026-12-10_charge_efficiency_shapes", "slope_%g" % SLOPE, "qc_run%s.json" % Q.TAG)
    out = {"label": "probe, closed worlds; the proposed prior of the phi-average of O; nothing here is a result", "prior": "present" if OFF_ else "proposed",
           "smoke": Q.SMOKE, "worlds": {}, "tests": {}, "predictions": {},
           "solver": {"solves": len(recs), "solves_with_five_failed_before_the_last_iteration": early, "largest_full_step_at_an_end_point": (max(ends) if ends else None),
                      "solves_above_the_valve": int(sum(v > SB.VALVE for v in ends))}}
    W = out["worlds"]
    for nm in WORLDS.split(","):
        path = ref_s if nm == "Q3" else ref_q
        if not os.path.exists(path):
            continue
        old, cur = load(path, nm), new[nm]
        w = W[nm] = {"truth_common_d": cur["truth"][32]}
        for lab in ("without", "with"):
            a, b = old[lab], cur[lab]
            diff = (np.array(b["centre"]) - np.array(a["centre"])) / np.array(a["sd_post"])
            w[lab] = {"common_d": {"present": a["centre"][32], "proposed": b["centre"][32]}, "posterior_error_common_d": {"present": a["sd_post"][32], "proposed": b["sd_post"][32]},
                      "posterior_over_prior_sd_of_the_reading_common_d": {"present": a["rho"][32], "proposed": b["rho"][32]},
                      "d_per_eta_bin": {"present": a["centre"][24:32], "proposed": b["centre"][24:32]},
                      "posterior_error_d_per_eta_bin": {"present": a["sd_post"][24:32], "proposed": b["sd_post"][24:32]},
                      "largest_difference_of_scale_K_L_in_present_posterior_errors": float(np.abs(diff[:24]).max()),
                      "largest_difference_of_the_33_readings_in_present_posterior_errors": float(np.abs(diff).max()),
                      "chi2": {"present": a["chi2"], "proposed": b["chi2"]}, "iterations": {"present": a["iterations"], "proposed": b["iterations"]}}
    T, P_ = out["tests"], out["predictions"]
    if OFF_ and "Q1" in W:
        worst = max(W["Q1"][lab]["largest_difference_of_the_33_readings_in_present_posterior_errors"] for lab in ("without", "with"))
        T["KR1"] = {"largest_difference_in_posterior_errors": worst, "judged": bool(not early), "pass": (bool(worst < 1e-6) if not early else None)}
    if not OFF_:
        if "Q1" in W:
            v = W["Q1"]["with"]
            frac = v["common_d"]["proposed"] / 1e-3
            P_["PD2"] = {"recovered_fraction": frac, "present": v["common_d"]["present"] / 1e-3, "hit": bool(0.975 <= frac <= 1.000)}
            sd = v["posterior_error_common_d"]["proposed"]
            P_["PD3"] = {"posterior_error_common_d": sd, "present": v["posterior_error_common_d"]["present"], "hit": bool(1.00e-4 <= sd <= 1.06e-4)}
        if "Q2" in W:
            a, b = W["Q2"]["without"], W["Q2"]["with"]
            pull = b["common_d"]["proposed"] / b["posterior_error_common_d"]["proposed"]
            P_["PD4"] = {"common_d_without": a["common_d"]["proposed"], "common_d_with": b["common_d"]["proposed"], "with_in_posterior_errors": pull,
                         "hit": bool(-1.00e-3 <= a["common_d"]["proposed"] <= -0.90e-3 and abs(pull) <= 1.5)}
        if all(k in W for k in ("Q1", "Q2", "Q3")):
            mv = {k: W[k]["with"]["largest_difference_of_scale_K_L_in_present_posterior_errors"] for k in ("Q1", "Q2", "Q3")}
            P_["PD5"] = {"largest_by_world": mv, "hit": bool(max(mv.values()) < 0.1)}
        if "Q3" in W:
            v = W["Q3"]["with"]
            fake, c_new, c_old = v["common_d"]["proposed"], v["chi2"]["proposed"][2][0], v["chi2"]["present"][2][0]
            P_["PD6"] = {"faked_common_d": fake, "present": v["common_d"]["present"], "chi2_charge_rows_at_the_centre": c_new, "present_chi2": c_old,
                         "hit": bool(4.8e-4 <= fake <= 5.1e-4 and abs(c_new / 43.7 - 1.0) <= 0.10)}
    name = "dp_run%s%s%s.json" % ("_off" if OFF_ else "", "" if OFF_ else VAR, Q.TAG)
    json.dump(out, open(os.path.join(HERE, name), "w", encoding="utf-8"), indent=1)
    for nm, w in W.items():
        for lab in ("without", "with"):
            v = w[lab]
            print("%s %-7s common d: present %+.4e +- %.3e | %s %+.4e +- %.3e ; scale, K, L differ by at most %.3f present posterior errors"
                  % (nm, lab, v["common_d"]["present"], v["posterior_error_common_d"]["present"], out["prior"], v["common_d"]["proposed"], v["posterior_error_common_d"]["proposed"],
                     v["largest_difference_of_scale_K_L_in_present_posterior_errors"]), flush=True)
    print("solver: %d solves, five failed before the last iteration in %s, largest full step at an end point %s, %d above the valve"
          % (len(recs), early, ("%.4f" % max(ends)) if ends else "n/a", out["solver"]["solves_above_the_valve"]), flush=True)
    print("tests: " + json.dumps(T), flush=True)
    print("predictions: " + json.dumps(P_), flush=True)


if __name__ == "__main__":
    main()
