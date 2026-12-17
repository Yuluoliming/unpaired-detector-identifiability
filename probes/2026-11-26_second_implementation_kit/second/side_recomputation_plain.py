# -*- coding: utf-8 -*-
"""Recomputation of J at theta_1 (6.3 item 4) under two readings fixed by the coordinator:

R1. one-entry covariance with plain weighted moments everywhere (reading 'plain'); n / (n - 1) only in the
    variance statistic itself.
R2. the expected centre m is not redone: it is the one computed with J and C at zero and the original V_tot.

Everything else as in side_recomputation.npz: J and J2 around theta_1 with the same steps, C and expected
pairs at theta_1, table of bins unchanged, V_m from the same 24 models at theta = 0 with the recomputed
A, J, C, iteration continued from theta_1 with the count restarting at 1, stopping rule with the
recomputed sqrt(V_tot).

Writes side_recomputation_plain.npz.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3second as g  # noqa: E402
import numpy as np  # noqa: E402
import run_kit  # noqa: E402

READING = "plain"
answers, diag, extra = run_kit.run(reading=READING, verbose=False)
with np.load(os.path.join(run_kit.INPUTS, "task.npz")) as t:
    n_d = {"Z": int(t["n_d_Z"]), "J": int(t["n_d_J"])}
prior = g.PRIOR_WIDTH
Pinv = extra["Pinv"]
m1, m2, model = extra["m1"], extra["m2"], extra["model"]
sigma_0 = extra["sigma_tot"]
theta_1 = extra["theta_1"]
used = {"Z": answers["used_Z"], "J": answers["used_J"]}

triggered = bool(np.any(np.abs(theta_1) > 2.0 * prior))
print("theta_1 / prior width:", np.round(theta_1 / prior, 4).tolist())
print("recomputation triggered:", triggered)
if not triggered:
    raise SystemExit("not triggered under this reading: nothing written")
first_move = float(np.max(np.abs(theta_1) / sigma_0))        # the first step starts from zero

blocks = []
for res in ("Z", "J"):
    s = m1.samples[res]
    mom = g.bin_moments(*s.entries(theta_1), s.n_bins, full=True)
    expected = n_d[res] * mom["sw"] / (s.sum_of_pair_weights * s.draws_per_pair)
    cov = g.per_entry_covariance(mom, READING)
    u = used[res]
    if np.any(mom["n"][u] == 0) or not np.all(np.isfinite(cov[u])):
        raise RuntimeError("a bin of the table is empty or its covariance is not finite at theta_1: stop (6.1 item 6)")
    blocks.append(cov[u] / expected[u][:, None, None])
C_r, Cinv_r = g.block_diagonal(np.concatenate(blocks, axis=0))
J_r = m1.derivative(theta_1)
J2_r = m2.derivative(theta_1)
F_r, A_r, Ainv_r, V_stat_r = g.information(J_r, J2_r, Cinv_r, Pinv)
V_m_r = g.model_covariance(answers["S_vm"], J_r, Cinv_r, Ainv_r)
V_tot_r = V_stat_r + V_m_r
sig_r = np.sqrt(np.diag(V_tot_r))

fit_r = g.fit(answers["S_obs"], model, J_r, C_r, Cinv_r, Pinv, sig_r, 0.1, 5, theta0=theta_1)
moves = np.array([first_move] + (np.abs(fit_r["moves"]) / sig_r).max(axis=1).tolist())
m = answers["m"]                                             # R2: not redone
pull = (fit_r["theta"] - m) / sig_r

np.savez(os.path.join(HERE, "side_recomputation_plain.npz"), theta_1=theta_1, J=J_r, J2=J2_r, C=C_r,
         V_tot=V_tot_r, theta_hat=fit_r["theta"], n_fits=np.int64(fit_r["n_fits"]),
         chi2=np.float64(fit_r["chi2"]), moves=moves, m=m, pull=pull)
print("n_fits", fit_r["n_fits"], "converged", fit_r["converged"], "chi2", repr(fit_r["chi2"]))
print("moves", [repr(float(v)) for v in moves])
print("m n_fits (not redone)", int(answers["m_n_fits"]))
print("theta_hat", fit_r["theta"].tolist())
print("pull", pull.tolist())
