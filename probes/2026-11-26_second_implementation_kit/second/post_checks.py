# -*- coding: utf-8 -*-
"""After run_kit.py.  Three things, none of which changes answers.npz:

1. A self-consistency check of the whole chain on the kit's files: the model's own statistics at theta_star
   are taken as the observation, the prior is made 1000 times wider, and the iteration is run to the end.
   The fit must then return theta_star.
2. side_information.npz: the first step theta_1, the path of the fit, the expected pairs of every bin.
3. side_recomputation.npz: what 6.3 item 4 gives when J is recomputed at theta_1 (the README says it is
   not triggered in this kit; in this implementation it is).  The assumptions are listed in report.md.
"""
import os
import sys
import json

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3second as g  # noqa: E402
import numpy as np  # noqa: E402
import run_kit  # noqa: E402

out = {}
answers, diag, extra = run_kit.run(verbose=False)
saved = np.load(os.path.join(HERE, "answers.npz"))
out["rerun_identical_to_answers_npz"] = bool(all(np.array_equal(saved[k], answers[k]) for k in run_kit.KEYS))

with np.load(os.path.join(run_kit.INPUTS, "task.npz")) as t:
    theta_star = np.asarray(t["theta_star"], dtype=np.float64)
    n_d = {"Z": int(t["n_d_Z"]), "J": int(t["n_d_J"])}
prior = g.PRIOR_WIDTH
J, C, Cinv = answers["J"], answers["C"], extra["Cinv"]
model, m1, m2 = extra["model"], extra["m1"], extra["m2"]
sigma_tot = extra["sigma_tot"]

# ---- 1. self-consistency ---------------------------------------------------
wide = np.diag(1.0 / (1000.0 * prior) ** 2)
checks = {}
for label, mdl in (("model", model), ("second reference model", m2)):
    r = g.fit(mdl(theta_star), mdl, J, C, Cinv, wide, sigma_tot, 1e-6, 200)
    checks[label] = dict(converged=bool(r["converged"]), n_fits=int(r["n_fits"]),
                         largest_difference_over_sqrt_V_tot=float(np.max(np.abs(r["theta"] - theta_star) / sigma_tot)),
                         chi2=r["chi2"])
out["self_consistency_wide_prior"] = checks

# ---- 2. side information -----------------------------------------------------
np.savez(os.path.join(HERE, "side_information.npz"), theta_1=extra["theta_1"], thetas=extra["thetas"],
         m_thetas=extra["m_thetas"], expected_pairs_Z=extra["expected_Z"], expected_pairs_J=extra["expected_J"])

# ---- 3. recomputation at theta_1 ---------------------------------------------
theta_1 = extra["theta_1"]
used = {"Z": answers["used_Z"], "J": answers["used_J"]}
Pinv = extra["Pinv"]
rec = {}
try:
    blocks = []
    emptied = 0
    for res in ("Z", "J"):
        s = m1.samples[res]
        mom = g.bin_moments(*s.entries(theta_1), s.n_bins, full=True)
        expected = n_d[res] * mom["sw"] / (s.sum_of_pair_weights * s.draws_per_pair)
        cov = g.per_entry_covariance(mom)
        u = used[res]
        emptied += int((mom["n"][u] == 0).sum())
        if not np.all(np.isfinite(cov[u])):
            raise RuntimeError("covariance at theta_1 not finite in a bin of the table: stop (6.1 item 6)")
        blocks.append(cov[u] / expected[u][:, None, None])
    C_r, Cinv_r = g.block_diagonal(np.concatenate(blocks, axis=0))
    J_r = m1.derivative(theta_1)
    J2_r = m2.derivative(theta_1)
    F_r, A_r, Ainv_r, V_stat_r = g.information(J_r, J2_r, Cinv_r, Pinv)
    V_m_r = g.model_covariance(answers["S_vm"], J_r, Cinv_r, Ainv_r)
    V_tot_r = V_stat_r + V_m_r
    sig_r = np.sqrt(np.diag(V_tot_r))
    fit_r = g.fit(answers["S_obs"], model, J_r, C_r, Cinv_r, Pinv, sig_r, 0.1, 5, theta0=theta_1)
    m_r = g.fit(m2(theta_star), m2, J_r, C_r, Cinv_r, Pinv, sig_r, 1e-3, 15)
    pull_r = (fit_r["theta"] - m_r["theta"]) / sig_r
    np.savez(os.path.join(HERE, "side_recomputation.npz"), theta_1=theta_1, J=J_r, J2=J2_r, C=C_r, F=F_r, A=A_r,
             V_stat=V_stat_r, V_m=V_m_r, V_tot=V_tot_r, theta_hat=fit_r["theta"], n_fits=np.int64(fit_r["n_fits"]),
             chi2=np.float64(fit_r["chi2"]), m=m_r["theta"], m_n_fits=np.int64(m_r["n_fits"]), pull=pull_r,
             delivered=np.sqrt(np.diag(V_tot_r + Ainv_r @ Pinv @ Ainv_r)))
    rec = dict(done=True, bins_of_the_table_empty_at_theta_1=emptied, n_fits=int(fit_r["n_fits"]),
               converged=bool(fit_r["converged"]), chi2=fit_r["chi2"], m_converged=bool(m_r["converged"]),
               m_n_fits=int(m_r["n_fits"]), theta_hat=fit_r["theta"].tolist(), m=m_r["theta"].tolist(),
               pull=pull_r.tolist(), sqrt_diag_V_tot=sig_r.tolist(),
               largest_change_of_theta_hat_in_units_of_sqrt_V_tot=float(np.max(np.abs(fit_r["theta"] - answers["theta_hat"]) / sigma_tot)),
               largest_change_of_pull=float(np.max(np.abs(pull_r - answers["pull"]))))
except Exception as exc:  # the side study must not hide a stop: record it
    rec = dict(done=False, stopped_with=repr(exc))
out["side_recomputation"] = rec

with open(os.path.join(HERE, "post_checks.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1))
