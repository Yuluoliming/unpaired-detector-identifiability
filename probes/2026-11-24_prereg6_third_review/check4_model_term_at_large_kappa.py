# -*- coding: utf-8 -*-
"""Third independent review of section 6: check 4.  Reviewer's check, not a result.  Reads only; CPU only.

Question (6.3 item 5, criterion 3, and the line of 6.10 "V_m when theta is large"): after J and C are recomputed
at theta_1, the text computes V_m from the same 200 models AT ZERO, S_r(0).  The fit, however, evaluates its
model near theta_hat.  Does the fluctuation of a model at kappa = 0.75 differ from the one at zero?

Ten models (the first ten of the sandbox's V_m set, same seeds) are evaluated at zero and at the expected centre
m of the run "kappa of both groups at 5 prior widths".  J and C are recomputed at m from the first reference
model.  A is taken as F + P^-1 (the cross product with the second reference model is left out to save time; the
sandbox found the two within 1.5 per cent).  No pseudo-experiment is run.
"""
import glob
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

N_MODELS = 10
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
t0 = time.time()
G3.setup(None)
P = {"Z": G3.load_pool_z(os.path.join(SAND, "pool_Z.npz")), "J": G3.pool_j()}
with np.load(os.path.join(SAND, "config_K.npz")) as z:
    cfg = {k: z[k] for k in z.files}
used = {r: cfg["used_" + r] for r in "ZJ"}
n_d = json.loads(str(cfg["n_d"]))
with np.load(os.path.join(SAND, "pe_K_kappa5_000_005.npz")) as z:
    t1, theta_star, err_rec = z["m"], z["theta_star"], z["err"][0]
print("theta* kappa:", theta_star[[1, 7]].tolist(), " point of evaluation (stored m) kappa:", np.round(t1[[1, 7]], 4).tolist(), flush=True)

# ---- J and C at t1 from the first reference model (as run_sandbox3.recompute_fn, first reference only)
a1 = {}
for i, res in enumerate("ZJ"):
    mdl = G3.reference_model(res, P[res], [G3.SEEDS["ref1"], i])
    s0 = G3.model_sums(mdl, t1)
    st, cov = G3.stats3(res, s0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a1[res] = {"jac": G3.jac_from(res, G3.plus_minus(mdl, t1)), "cov": cov, "stats": st,
                   "expect": float(n_d[res]) * s0[:, 0] / (mdl["w_total"] * mdl["n_rep"])}
    del mdl
    print("reference", res, "done at %.0f s" % (time.time() - t0), flush=True)
C1 = G3.covariance3(used, a1)
J1 = G.flat({r: a1[r]["jac"] for r in "ZJ"}, used, 2)
print("J and C at the point finite:", bool(np.isfinite(C1).all() and np.isfinite(J1).all()))
Ci1 = np.linalg.inv(C1)
Pinv = np.diag(1.0 / cfg["prior"] ** 2)
F1 = J1.T @ Ci1 @ J1
A1i = np.linalg.inv(F1 + Pinv)
G1 = A1i @ J1.T @ Ci1
V_stat1 = A1i @ F1 @ A1i

# ---- V_m as the text has it: the 200 stored models at zero, with the recomputed J, C, A
vz, vj = [], []
for p in sorted(glob.glob(os.path.join(SAND, "vm_*.npz"))):
    with np.load(p) as f:
        vz.append(f["Z"])
        vj.append(f["J"])
vm = {"Z": np.concatenate(vz), "J": np.concatenate(vj)}
ms0_all = G.flat({r: G3.stats3(r, vm[r])[0] for r in "ZJ"}, used)
d_text_all = (ms0_all - ms0_all.mean(axis=0)) @ G1.T
V_m_text = np.cov(d_text_all.T, ddof=1)
e_text = np.sqrt(np.diag(V_stat1 + V_m_text))
print("sqrt(V_tot) recomputed here   kappa_g0 %.4f kappa_g1 %.4f   (the sandbox's recomputed error: %.4f, %.4f)"
      % (e_text[1], e_text[7], err_rec[1], err_rec[7]))

# ---- the same ten models at zero and at t1
s_zero, s_at = [], []
for r in range(N_MODELS):
    row0, row1 = {}, {}
    for i, res in enumerate("ZJ"):
        m = G3.model_for_pe(res, P[res], [G3.SEEDS["vm"], r, i])
        if r == 0:
            z0 = G3.model_sums(m, None)
            print("model 0", res, "sums at zero equal to the stored ones:", bool(np.allclose(z0, vm[res][0], rtol=1e-9, atol=1e-9)), flush=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            row1[res] = G3.stats3(res, G3.model_sums(m, t1))[0]
        del m
    s_at.append(G.flat(row1, used))
    print("model", r, "done at %.0f s" % (time.time() - t0), flush=True)
s_at = np.array(s_at)
s_zero = ms0_all[:N_MODELS]
print("statistics at the point finite:", bool(np.isfinite(s_at).all()))
d_true = (s_at - s_at.mean(axis=0)) @ G1.T
d_text = (s_zero - s_zero.mean(axis=0)) @ G1.T
sd_true, sd_text = d_true.std(axis=0, ddof=1), d_text.std(axis=0, ddof=1)
ratio = sd_true / sd_text
corr = np.array([np.corrcoef(d_true[:, i], d_text[:, i])[0, 1] for i in range(12)])
print("\nparameter   sd of model shift, models at the point / models at zero (same ten models)   correlation of the two")
for i, n in enumerate(NAMES):
    print("  %-9s %.2f   %.2f" % (n, ratio[i], corr[i]))
V_m_true_diag = np.diag(V_m_text) * ratio ** 2
width = np.sqrt((np.diag(V_stat1) + V_m_true_diag) / (np.diag(V_stat1) + np.diag(V_m_text)))
print("\npull width implied (true V_m = text V_m x ratio^2):", " ".join("%.2f" % w for w in width))
print("V_m(text) / V_stat at the point:", " ".join("%.2f" % x for x in np.diag(V_m_text) / np.diag(V_stat1)))
out = {"note": "reviewer's check, not a result; ten models; A = F + P^-1", "point": t1.tolist(), "ratio_sd": ratio.tolist(),
       "correlation": corr.tolist(), "implied_pull_width": width.tolist(), "sqrt_V_stat_at_point": np.sqrt(np.diag(V_stat1)).tolist(),
       "sqrt_V_m_text": np.sqrt(np.diag(V_m_text)).tolist(), "sqrt_V_tot_text": e_text.tolist(), "seconds": time.time() - t0}
with open(os.path.join(HERE, "check4_output.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("done in %.0f s" % (time.time() - t0))
