# -*- coding: utf-8 -*-
"""Replace the baseline kbase4.json by the converged fit of the same model (probe; CPU, no fit is run).

Label: probe; my decision of a technical detail (Fable).  Why: kbase4.json was adopted on 2026-12-04 by the rule
written into kbase4.py (the fit with the quadratic form in c, s, if self-consistent).  The file adopted then was a
fit whose two Gauss-Newton passes ended at the cap of 40 iterations (its "iters" is [40, 40]); it is not a minimum.
The rule did not ask for the solver to have converged; that is the rule's gap, and mine.  The same model fitted with
the damped solver (tp_lm.py; five starts end at one point, both passes converged) is kbase4_Vq_lm.json.  The rule's
conditions are checked again on it (closure of the fit made with the form within 0.3 data errors; starts end at one
fit), and then

  kbase4_adopted_Vq_at_the_cap_2026-12-04.json   the file that was kbase4.json until now
  kbase4.json                                    kbase4_Vq_lm.json plus "adopted_from": "Vq_lm" and an "adoption" block

It refuses to run if a condition does not hold or if kbase4.json is not the capped Vq adoption.
Which fit the twelve-parameter side reports (this one, c = s = 0, or c, s at the phi rows' values) is not decided
here: holding four of the frozen twelve is a change of a frozen configuration and is Ziqing's to decide.
usage: python -B tp_adopt_lm.py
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
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
sha = lambda n: hashlib.sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest()
KEPT = "kbase4_adopted_Vq_at_the_cap_2026-12-04.json"

old = J("kbase4.json")
assert old.get("adopted_from") == "Vq" and list(old["iters"]) == [40, 40], "kbase4.json is not the capped Vq adoption: nothing to do"
new, cl, lm = J("kbase4_Vq_lm.json"), J("tp_closure_Vq_lm.json"), J("tp_lm_Vq.json")
assert new.get("solver") == "lm" and not new.get("passes_at_the_cap"), "the replacement is not a converged fit of the damped solver"
assert cl["fit"] == "Vq_lm" and np.allclose(cl["theta_new"], new["theta"], rtol=0, atol=1e-12)
closure = {k: [float(v[0]), v[1]] for k, v in cl["largest_in_data_errors"].items() if k in ("J mean", "J var", "Z mean", "Z var")}
assert max(v[0] for v in closure.values()) <= 0.3, "the closure line of the rule does not hold"
sg = np.array(new["sigma"][:12])
ends = [(k, r) for k, r in lm["runs"].items()] if isinstance(lm["runs"], dict) else [(str(i), r) for i, r in enumerate(lm["runs"])]
chi = [float(r["chi2"]) for _, r in ends]
far = [float(np.max(np.abs((np.array(r["theta"]) - np.array(new["theta"])) / sg))) for _, r in ends]
spread = {"starts": [k for k, _ in ends], "chi2_spread": max(chi) - min(chi), "largest_move_of_the_twelve_in_errors": max(far)}
assert spread["chi2_spread"] < 1e-2 and spread["largest_move_of_the_twelve_in_errors"] < 1e-2, "the starts do not end at one fit"
mv = (np.array(new["theta"]) - np.array(old["theta"])) / np.array(old["sigma"][:12])
shutil.copyfile(os.path.join(HERE, "kbase4.json"), os.path.join(HERE, KEPT))
out = dict(new)
out["adopted_from"] = "Vq_lm"
out["adoption"] = {
    "date": "2026-12-04",
    "replaces": {"file": KEPT, "sha256": sha(KEPT), "defect": "both Gauss-Newton passes of the stored fit ended at the cap of 40 iterations; not a minimum "
                 "(found through the failed known answer KU1 of tp_hold_starts.py and the stored iters)", "chi2": float(old["chi2"]), "iters": list(old["iters"])},
    "rule": "as on the first adoption (kbase4.py, written before the fits with the form), read again on the converged fit; added now: both passes of the "
            "solver must have converged (not at their cap)",
    "solver": {"name": "Levenberg-Marquardt on the same residuals and numerical Jacobian (tp_lm.py)", "passes": new.get("solver_last_passes"),
               "iters": list(new["iters"]), "freeze_cycles": new.get("freeze_cycles")},
    "closure_largest_in_data_errors": closure,
    "starts": spread,
    "chi2": float(new["chi2"]), "chi2_minus_capped": float(new["chi2"] - old["chi2"]),
    "moves_against_the_capped_fit_in_its_errors": {n: float(v) for n, v in zip(NAMES, mv)},
    "not_redone_on_this_fit": ["the systematic table (systematics_q/ was made with capped fits; entries below about 0.5 of an error are not reliable)",
                               "the injection test (each fit takes 30 to 60 s with the damped solver; injection_zh/ is on the fit with c = s = 0)"],
    "caveats": [
        "c_g0 = %.2e +- %.1e is the width the Z variance rows ask for, not a first harmonic in phi: the phi-binned rows of 2026-12-03 give "
        "c_g0 = (-0.9 +- 0.6)e-4, and with this c_g0 the Z spectrum per 1 GeV bin is described worse than with c = s = 0 "
        "(chi2 of cell 4: 714 against 137; probes/2026-12-04_remaining_nonclosure/rn_z_shape.json).  None of c_g0, s_g0, c_g1, s_g1 is a reading."
        % (new["theta"][2], new["sigma"][2]),
        "the J/psi window asks for 1.075 +- 0.029 times its background on this fit (tp_bg_scan_Vq_lm.json); 0.983 +- 0.022 with c = s = 0",
        "the J/psi charge rows are not closed (sum of squares %.1f over 8 rows)" % float(np.dot(new["rows"]["J charge"], new["rows"]["J charge"])),
        "which of the three fits is reported (this one; c = s = 0, kbase4_Vzh.json; c, s at the phi rows' values) is not decided here",
        "probe; my implementation; no second implementation; sandbox numbers, not results"]}
json.dump(out, open(os.path.join(HERE, "kbase4.json"), "w", encoding="utf-8"), indent=1)
print("kbase4.json <- Vq_lm   sha256", sha("kbase4.json"))
print("previous kept as %s   sha256 %s" % (KEPT, out["adoption"]["replaces"]["sha256"]))
print("closure", closure)
print("starts", spread)
print("chi2 %.4f (capped %.4f, difference %+.4f)" % (new["chi2"], old["chi2"], new["chi2"] - old["chi2"]))
print("moves against the capped fit (its errors):", " ".join("%s %+.2f" % (n, v) for n, v in zip(NAMES, mv)))
