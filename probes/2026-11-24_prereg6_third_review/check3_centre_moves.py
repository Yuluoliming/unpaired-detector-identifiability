# -*- coding: utf-8 -*-
"""Third independent review of section 6: check 3.  Reviewer's check, not a result.  Reads only; CPU only.

The sandbox report says the expected centre m of two injections (K eps_g0 -, S kappa_g0 +) was "still moving
after the 15 allowed (not looked into)".  This rebuilds the second reference model from its seed (as the driver
does), repeats the noise-free iteration of 6.4 for K eps_g0 - with 30 fits allowed and prints the size of every
move, so that one can see at what level the iteration stalls.  No pseudo-experiment is run.
"""
import json
import os
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAND = os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox", "parts3")
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))

import g3fit as G      # noqa: E402
import g3fit3 as G3    # noqa: E402

RUN, CFG = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("K_eps_g0_m", "K")
t0 = time.time()
G3.setup(None)
P = {"Z": G3.load_pool_z(os.path.join(SAND, "pool_Z.npz")), "J": G3.pool_j()}
with np.load(os.path.join(SAND, "config_%s.npz" % CFG)) as z:
    cfg = {k: z[k] for k in z.files}
used = {r: cfg["used_" + r] for r in str(cfg["which"])}
err = np.sqrt(np.diag(cfg["V_tot"]))
with open(os.path.join(SAND, "runs.json"), encoding="utf-8") as fh:
    theta = np.array(json.load(fh)[RUN]["theta"])
# the second reference model, exactly as run_sandbox3.ref_models("ref2", P)
seed = [G3.SEEDS["ref2"]]
refs2 = {res: G3.reference_model(res, P[res], seed + [i]) for i, res in enumerate(("Z", "J")) if res in used}
print("models built in %.0f s" % (time.time() - t0), flush=True)

trace = []


def stat2(t):
    s = G3.stat_vec(refs2, t, used)
    trace.append(np.array(t, dtype=np.float64))
    return s


with np.errstate(divide="ignore", invalid="ignore"):
    S_obs = stat2(theta)
    # check against what the sandbox stored: S2 at zero
    s20 = G3.stat_vec(refs2, np.zeros(12), used)
    print("S2(0) identical to the stored one:", bool(np.array_equal(s20, cfg["S2_0"])),
          "max abs diff %.3g" % float(np.max(np.abs(s20 - cfg["S2_0"]))), flush=True)
    trace.clear()
    c = G3.fit3(S_obs, stat2, cfg["J"], cfg["C"], cfg["prior"], err, max_fits=30, tol=0.0)
moves = np.array(c["moves"])
its = np.array(trace)                                  # theta at which S was evaluated: iterate k
print("moves (largest over the twelve parameters, in errors), fit 1 to 30:")
print(" ".join("%.1e" % m for m in moves))
with np.load(os.path.join(SAND, "pe_%s_000_025.npz" % RUN)) as z:
    m_stored = z["m"]
it_all = np.vstack([its[1:], c["theta_hat"][None]])     # iterates after fit 1..30
print("iterate after 15 fits minus the stored m, in errors:", np.round((it_all[14] - m_stored) / err, 6).tolist())
late = it_all[14:]
print("spread of the iterates 15 to 30, in errors (max - min per parameter):", np.round((late.max(axis=0) - late.min(axis=0)) / err, 5).tolist())
print("iterate 15 minus mean of iterates 15 to 30, in errors:", np.round((it_all[14] - late.mean(axis=0)) / err, 5).tolist())
# is S2 a step function at this scale?  move eps_g0 by 1e-4 and 1e-3 errors and count the statistics that change
with np.errstate(divide="ignore", invalid="ignore"):
    base = G3.stat_vec(refs2, late.mean(axis=0), used)
    for f in (1e-4, 1e-3, 1e-2):
        t = late.mean(axis=0).copy()
        t[5] += f * err[5]
        d = G3.stat_vec(refs2, t, used) - base
        lin = cfg["J2"][:, 5] * f * err[5]
        sig = np.sqrt(np.diag(cfg["C"]))
        print("eps_g0 moved by %.0e errors: statistics that changed %d of %d; largest |change - J2 step| in units of the data error of the statistic %.2e; largest |J2 step| %.2e"
              % (f, int(np.count_nonzero(d)), d.size, float(np.max(np.abs(d - lin) / sig)), float(np.max(np.abs(lin) / sig))))
out = {"note": "reviewer's check, not a result", "run": RUN, "moves": moves.tolist(), "iterates_in_errors_minus_stored_m": ((it_all - m_stored) / err).tolist(),
       "seconds": time.time() - t0}
with open(os.path.join(HERE, "check3_output_%s.json" % RUN), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("done in %.0f s" % (time.time() - t0))
