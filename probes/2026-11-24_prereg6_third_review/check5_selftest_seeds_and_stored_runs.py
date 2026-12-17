# -*- coding: utf-8 -*-
"""Third independent review of section 6: check 5.  Reviewer's check, not a result.  Reads only.

a. g3fit3.self_test (known answers 0(a) to 0(d) on artificial statistics) with its own seed and with twelve
   other seeds: which items fail.  The formal run must use seeds the sandbox did not use.
b. From the stored pseudo-experiments of the sandbox: how many out-of-family pseudo-experiments have p < 0.05;
   the largest |theta_hat| / prior of the ordinary runs (the trigger of 6.3 item 5 is at 2); the full-simulation
   configuration: distance of the trigger from the expected centre in errors.
"""
import glob
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAND = os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox", "parts3")
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
import g3fit3 as G3    # noqa: E402

NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
out = {"note": "reviewer's check, not a result", "self_test": {}}
for s in (None, 20261124, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
    o = G3.self_test(seed=s)
    bad = {k: v for k, v in o.items() if isinstance(v, list) and not v[3]}
    out["self_test"][str(s)] = {"all_pass": o["all_pass"], "failed": bad, "0c_distance_to_root_in_errors": o["0c_fixed_point_equals_root"][0],
                                "0d": o["0d_V_m_of_200_models"][0]}
    print("seed", s, "all pass", o["all_pass"], "| 0(c) distance of m from the root %.2e errors" % o["0c_fixed_point_equals_root"][0],
          "| 0(d) %.3f" % o["0d_V_m_of_200_models"][0], "| failed:", list(bad))

runs = {}
for p in sorted(glob.glob(os.path.join(SAND, "pe_*.npz"))):
    n = os.path.basename(p)[3:-12]
    with np.load(p) as z:
        runs.setdefault(n, []).append({k: z[k] for k in ("theta_hat", "chi2", "prior", "err0")})
ref = np.concatenate([r["chi2"] for n, v in runs.items() if n.startswith("K_") and "oof" not in n and "kappa5" not in n for r in v])
print("\nreference chi2: n %d mean %.1f sd %.1f" % (ref.size, ref.mean(), ref.std(ddof=1)))
for n in ("K_oof_a", "K_oof_d"):
    c = np.concatenate([r["chi2"] for r in runs[n]])
    p = np.array([(1 + np.sum(ref >= x)) / (ref.size + 1) for x in c])
    out[n] = {"mean_chi2": float(c.mean()), "increment": float(c.mean() - ref.mean()), "n_p_below_0.05": int((p < 0.05).sum()), "median_p": float(np.median(p))}
    print(n, out[n])
print("\nordinary runs: largest |theta_hat| / prior, and the distance of 2 prior widths from zero in errors, for the parameter concerned")
for n, v in runs.items():
    if "kappa5" in n:
        continue
    t, pr, e = np.concatenate([r["theta_hat"] for r in v]), v[0]["prior"], v[0]["err0"]
    rr = np.max(np.abs(t) / pr, axis=0)
    i = int(np.argmax(rr))
    if rr[i] > 1.0:
        print("  %-16s %-9s largest %.2f prior widths; error = %.2f prior widths; trigger at %.1f errors from zero" % (n, NAMES[i], rr[i], e[i] / pr[i], 2 * pr[i] / e[i]))
with np.load(os.path.join(SAND, "config_F.npz")) as z:
    eF, pr = np.sqrt(np.diag(z["V_tot"])), z["prior"]
with open(os.path.join(SAND, "fs.json"), encoding="utf-8") as fh:
    fs = json.load(fh)
print("\nfull-simulation world: injected parameter, theta* / prior, (2 prior - m) / error")
for k, v in fs["injections"].items():
    if k != "zero":
        i = NAMES.index(k)
        print("  %-9s %.2f  %.1f" % (k, v["theta_star"][i] / pr[i], (2 * pr[i] - v["m_i"]) / eF[i]))
with open(os.path.join(HERE, "check5_output.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
