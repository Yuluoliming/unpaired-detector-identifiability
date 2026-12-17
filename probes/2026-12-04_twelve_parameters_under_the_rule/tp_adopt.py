# -*- coding: utf-8 -*-
"""Adopt the fit made with the quadratic form in c, s (Vq) as the baseline kbase4.json (probe; CPU, no fit is run).

Label: probe; my decision of a technical detail (Fable), by the rule written into kbase4.py before the fits with the
form were made.  Checks the rule's conditions from the stored files and writes

  kbase4_adopted_Vf_2026-12-04.json   the file that was kbase4.json until now (Vf with its adoption block); the
                                      folders systematics/ and injection/ were run against it
  kbase4.json                         kbase4_Vq.json plus "adopted_from": "Vq" and an "adoption" block

It refuses to run if a condition of the rule does not hold, or if kbase4.json is not the Vf adoption.
usage: python -B tp_adopt.py
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
EIGHT = (0, 1, 4, 5, 6, 7, 10, 11)
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
sha = lambda n: hashlib.sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest()

old = J("kbase4.json")
assert old.get("adopted_from") == "Vf", "kbase4.json is not the Vf adoption: nothing to do"
vq, vf, cl, chk = J("kbase4_Vq.json"), J("kbase4_Vf.json"), J("tp_closure_Vq.json"), J("tp_quad_cs0_check.json")
assert cl["fit"] == "Vq" and np.allclose(cl["theta_new"], vq["theta"], rtol=0, atol=1e-12)
big = cl["largest_in_data_errors"]
closure = {k: [float(v[0]), v[1]] for k, v in big.items() if k in ("J mean", "J var", "Z mean", "Z var")}
assert max(v[0] for v in closure.values()) <= 0.3, "the closure line of the rule does not hold"
starts = {n: J("kbase4_%s.json" % n) for n in ("Vq", "Vq_s3", "Vq_s4", "Vq_s0")}
sg = np.array(vq["sigma"][:12])
spread = {"chi2": float(max(s["chi2"] for s in starts.values()) - min(s["chi2"] for s in starts.values())),
          "largest_move_of_the_twelve_in_errors": float(max(np.max(np.abs((np.array(s["theta"]) - np.array(vq["theta"])) / sg)) for s in starts.values()))}
assert spread["chi2"] < 1e-3 and spread["largest_move_of_the_twelve_in_errors"] < 1e-3, "the starts do not end at one fit"
mv = (np.array(vq["theta"]) - np.array(vf["theta"])) / np.array(vf["sigma"][:12])
rerun = bool(np.max(np.abs(mv[list(EIGHT)])) > 0.5)
shutil.copyfile(os.path.join(HERE, "kbase4.json"), os.path.join(HERE, "kbase4_adopted_Vf_2026-12-04.json"))
new = dict(vq)
new["adopted_from"] = "Vq"
new["adoption"] = {
    "date": "2026-12-04",
    "rule": "written in kbase4.py before the fits with the form: if the form passes its check and the Vq fit of lowest chi2 is self-consistent "
            "(closure as it is within 0.3 data errors in every mean and variance entry), that fit becomes kbase4.json and Vf is kept as "
            "kbase4_Vf.json; the systematic table and the injection test are rerun on it if any of a, kappa, d, eps moved by more than 0.5 of Vf's errors",
    "closure_largest_in_data_errors": closure,
    "four_starts": {"files": sorted(starts), "spread": spread},
    "moves_against_Vf_in_Vf_errors": {n: float(v) for n, v in zip(NAMES, mv)},
    "rerun_of_systematics_and_injection_required": rerun,
    "deviation": "KQ3 as written failed: the form against exact passes at three points is off by up to %.3f data errors (my line was 0.1). "
                 "Written into tp_build.py before any fit with the form: the form is used under the closure line 0.3 of 2026-12-03, and the fit "
                 "made with it must pass its own closure (prediction PQ5: hit)." % chk.get("KQ3", {}).get("largest_in_data_errors", float("nan")),
    "previous": {"file": "kbase4_adopted_Vf_2026-12-04.json", "sha256": sha("kbase4_adopted_Vf_2026-12-04.json"),
                 "used_by": ["systematics/", "injection/"]},
    "caveats": [
        "c_g0 = %.2e +- %.1e is the width the Z variance rows ask for, not a first harmonic in phi: the phi-binned rows of 2026-12-03 give "
        "c_g0 = (-0.9 +- 0.6)e-4.  None of c_g0, s_g0, c_g1, s_g1 is a reading." % (vq["theta"][2], vq["sigma"][2]),
        "the J/psi charge rows are not closed (sum of squares %.1f over 8 rows); the control with a charge-symmetric pass map closes them" % float(np.dot(vq["rows"]["J charge"], vq["rows"]["J charge"])),
        "the J/psi mean rows of cells 8, 13, 18 stand at %+.1f, %+.1f, %+.1f" % (vq["rows"]["J mean"][3], vq["rows"]["J mean"][5], vq["rows"]["J mean"][7]),
        "the model-choice rows taken from the ladder were measured on linear tables",
        "probe; my implementation; no second implementation; sandbox numbers, not results"]}
json.dump(new, open(os.path.join(HERE, "kbase4.json"), "w", encoding="utf-8"), indent=1)
print("kbase4.json <- Vq   sha256", sha("kbase4.json"))
print("previous kept as kbase4_adopted_Vf_2026-12-04.json   sha256", new["adoption"]["previous"]["sha256"])
print("closure", closure)
print("four starts", spread)
print("moves against Vf (Vf errors):", " ".join("%s %+.2f" % (n, v) for n, v in zip(NAMES, mv)))
print("rerun required:", rerun, "  deviation:", new["adoption"]["deviation"][:120])
