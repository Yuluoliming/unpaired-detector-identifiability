# -*- coding: utf-8 -*-
"""Runs the second implementation on the kit's inputs and writes answers.npz.

Usage: python run_kit.py
Writes (all inside this folder): answers.npz, diagnostics.json, alternatives.npz
"""
import os
import sys
import json
import time

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3second as g  # noqa: E402
import numpy as np  # noqa: E402

INPUTS = os.path.normpath(os.path.join(HERE, "..", "inputs"))
RES = ("Z", "J")


def load_pair(prefix, inputs=INPUTS):
    out = {}
    for res in RES:
        with np.load(os.path.join(inputs, "%s_%s.npz" % (prefix, res)), allow_pickle=False) as f:
            out[res] = g.Sample({k: f[k] for k in f.files}, res)
    return out


class Model:
    """A Z sample and a J/psi sample; S(theta) on the used bins, the Z first."""

    def __init__(self, samples, used):
        self.samples = samples
        self.used = used

    def part(self, res, theta):
        return g.sample_statistics(self.samples[res], theta, self.used[res])

    def __call__(self, theta):
        return np.concatenate([self.part(res, theta) for res in RES])

    def derivative(self, theta0=None):
        """Central differences; the steps of c, s, d are ten times larger on the J/psi rows."""
        return np.concatenate([
            g.central_difference(lambda th, r=res: self.part(r, th), g.RESONANCE[res]["steps"], theta0)
            for res in RES], axis=0)


def run(inputs=INPUTS, reading="named_variance", prior_width=g.PRIOR_WIDTH, data_prefix="data",
        theta_star=None, fit_tol=0.1, fit_max=5, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    diag = {"reading_of_the_one_entry_covariance": reading}
    with np.load(os.path.join(inputs, "task.npz"), allow_pickle=False) as t:
        names = [str(x) for x in t["parameter_names"]]
        if theta_star is None:
            theta_star = np.asarray(t["theta_star"], dtype=np.float64)
        n_d = {"Z": int(t["n_d_Z"]), "J": int(t["n_d_J"])}
        n_vm = int(t["n_vm"])
    want_names = ["%s_g%d" % (p, gi) for gi in (0, 1) for p in g.PARAMETER_ORDER]
    if names != want_names:
        raise RuntimeError("parameter order of task.npz differs from the text: %s" % names)
    diag["parameter_names"] = names
    diag["theta_star"] = theta_star.tolist()
    P = np.diag(prior_width ** 2)
    Pinv = np.diag(1.0 / prior_width ** 2)

    ref1 = load_pair("ref1", inputs)
    ref2 = load_pair("ref2", inputs)

    # ---- table of used bins and C: first reference model at theta = 0 (6.1 items 2, 3; C1, C5)
    zero = np.zeros(12)
    used, blocks, expected_all = {}, [], {}
    for res in RES:
        s = ref1[res]
        mom = g.bin_moments(*s.entries(zero), s.n_bins, full=True)
        expected = n_d[res] * mom["sw"] / (s.sum_of_pair_weights * s.draws_per_pair)
        cov = g.per_entry_covariance(mom, reading)
        finite = np.all(np.isfinite(cov.reshape(s.n_bins, 9)), axis=1)
        enough = expected >= 100.0
        used[res] = enough & finite
        expected_all[res] = expected
        blocks.append(cov[used[res]] / expected[used[res]][:, None, None])
        eig_min = [float(np.linalg.eigvalsh(b).min()) for b in cov[used[res]]]
        diag["bins_" + res] = dict(
            all=int(s.n_bins), expected_at_least_100=int(enough.sum()),
            expected_at_least_100_but_covariance_not_finite=int((enough & ~finite).sum()),
            used=int(used[res].sum()),
            smallest_expected_pairs_among_used=float(expected[used[res]].min()) if used[res].any() else None,
            smallest_entries_of_ref1_among_used=float(mom["n"][used[res]].min()) if used[res].any() else None,
            used_blocks_not_positive_definite=int(sum(1 for e in eig_min if e <= 0.0)),
            entries_of_ref1_in_window_in_bins=float(mom["n"].sum()),
        )
    blocks = np.concatenate(blocks, axis=0)
    C, Cinv = g.block_diagonal(blocks)
    n_stat = C.shape[0]
    diag["n_statistics"] = int(n_stat)
    diag["nu"] = int(n_stat - 12)
    say("used bins: Z %d of %d, J/psi %d of %d; statistics %d" % (
        used["Z"].sum(), used["Z"].size, used["J"].sum(), used["J"].size, n_stat))

    m1 = Model(ref1, used)
    m2 = Model(ref2, used)
    S_ref1_at_zero = m1(zero)
    if not np.all(np.isfinite(S_ref1_at_zero)):
        raise RuntimeError("statistics of the first reference model at zero not finite")

    # ---- derivatives (6.1 item 4)
    J = m1.derivative()
    J2 = m2.derivative()

    # ---- 6.4
    F, A, Ainv, V_stat = g.information(J, J2, Cinv, Pinv)
    diag["A_smallest_eigenvalue"] = float(np.linalg.eigvalsh(A).min())
    diag["A_condition_number"] = float(np.linalg.cond(A))

    S_vm = np.empty((n_vm, n_stat))
    not_finite_vm = []
    for r in range(n_vm):
        S_vm[r] = Model(load_pair("vm_%02d" % r, inputs), used)(zero)
        bad = int((~np.isfinite(S_vm[r])).sum())
        if bad:
            not_finite_vm.append((r, bad))
    diag["vm_models_with_statistics_not_finite"] = not_finite_vm
    if not_finite_vm:
        raise RuntimeError("a statistic of a V_m model is not finite (C5 says this does not occur): %s" % not_finite_vm)
    V_m = g.model_covariance(S_vm, J, Cinv, Ainv)
    V_tot = V_stat + V_m
    sigma_tot = np.sqrt(np.diag(V_tot))
    delivered = np.sqrt(np.diag(V_tot + Ainv @ Pinv @ Ainv))
    rho_raw = delivered / prior_width
    rho = np.minimum(rho_raw, 1.0)
    diag["rho_before_the_cap_at_1"] = rho_raw.tolist()
    diag["sqrt_V_tot_over_sqrt_V_stat"] = (sigma_tot / np.sqrt(np.diag(V_stat))).tolist()

    # ---- pseudo-data: the layer with theta_star on the data files
    data = Model(load_pair(data_prefix, inputs), used)
    S_obs = data(theta_star)
    diag["statistics_of_the_pseudo_data_not_finite"] = int((~np.isfinite(S_obs)).sum())

    # ---- the fit (6.3)
    model = Model(load_pair("model", inputs), used)
    S_model_at_theta_star = model(theta_star)
    res_fit = g.fit(S_obs, model, J, C, Cinv, Pinv, sigma_tot, fit_tol, fit_max)
    theta_hat = res_fit["theta"]
    theta_1 = res_fit["thetas"][0]
    diag["fit"] = dict(
        n_fits=int(res_fit["n_fits"]), converged=bool(res_fit["converged"]), chi2=res_fit["chi2"],
        statistics_removed=int(res_fit["n_removed"]),
        first_step_over_prior_width=(theta_1 / prior_width).tolist(),
        recomputation_of_J_triggered=bool(np.any(np.abs(theta_1) > 2.0 * prior_width)),
        moves_over_sqrt_V_tot=(np.abs(res_fit["moves"]) / sigma_tot).max(axis=1).tolist(),
        first_move_already_below_the_stopping_line=bool(np.all(np.abs(res_fit["moves"][0]) < fit_tol * sigma_tot)),
    )

    # ---- expected centre m (6.4): S_obs = S2(theta_star), S(theta) = S2(theta), J and C of the first
    S2_star = m2(theta_star)
    if not np.all(np.isfinite(S2_star)):
        raise RuntimeError("S2(theta_star) has statistics that are not finite")
    res_m = g.fit(S2_star, m2, J, C, Cinv, Pinv, sigma_tot, 1e-3, 15)
    if not res_m["converged"]:
        raise RuntimeError("expected centre: moves still above 1e-3 sqrt(V_tot) after 15 fits: stop")
    m = res_m["theta"]
    m_1 = res_m["thetas"][0]
    diag["expected_centre"] = dict(
        n_fits=int(res_m["n_fits"]),
        first_step_over_prior_width=(m_1 / prior_width).tolist(),
        recomputation_of_J_triggered=bool(np.any(np.abs(m_1) > 2.0 * prior_width)),
        moves_over_sqrt_V_tot=(np.abs(res_m["moves"]) / sigma_tot).max(axis=1).tolist(),
        first_move_already_below_the_stopping_line=bool(np.all(np.abs(res_m["moves"][0]) < 1e-3 * sigma_tot)),
        prior_shift_in_units_of_sqrt_V_tot=((m - theta_star) / sigma_tot).tolist(),
    )
    pull = (theta_hat - m) / sigma_tot

    answers = dict(
        used_Z=used["Z"], used_J=used["J"], S_obs=S_obs, S_ref1_at_zero=S_ref1_at_zero,
        S_model_at_theta_star=S_model_at_theta_star, J=J, J2=J2, C=C, S_vm=S_vm, F=F, A=A, V_stat=V_stat,
        V_m=V_m, V_tot=V_tot, delivered=delivered, rho=rho, theta_hat=theta_hat,
        n_fits=np.int64(res_fit["n_fits"]), chi2=np.float64(res_fit["chi2"]), m=m,
        m_n_fits=np.int64(res_m["n_fits"]), pull=pull,
    )
    extra = dict(expected_Z=expected_all["Z"], expected_J=expected_all["J"], theta_1=theta_1,
                 thetas=res_fit["thetas"], m_thetas=res_m["thetas"], Cinv=Cinv, Ainv=Ainv, model=model,
                 m1=m1, m2=m2, Pinv=Pinv, sigma_tot=sigma_tot)
    return answers, diag, extra


KEYS = ("used_Z", "used_J", "S_obs", "S_ref1_at_zero", "S_model_at_theta_star", "J", "J2", "C", "S_vm", "F", "A",
        "V_stat", "V_m", "V_tot", "delivered", "rho", "theta_hat", "n_fits", "chi2", "m", "m_n_fits", "pull")


def main():
    t0 = time.time()
    answers, diag, extra = run()
    assert tuple(answers.keys()) == KEYS
    np.savez(os.path.join(HERE, "answers.npz"), **answers)

    # the other readings of the one-entry covariance (6.1 item 3): not part of the answers, for diagnosis only
    alt = {}
    diag["other_readings"] = {}
    for reading in ("mass_only", "plain"):
        a2, d2, _ = run(reading=reading, verbose=False)
        for k in ("C", "V_tot", "delivered", "theta_hat", "m", "pull", "chi2", "n_fits"):
            alt["%s__%s" % (reading, k)] = a2[k]
        same_table = bool(np.array_equal(a2["used_Z"], answers["used_Z"]) and np.array_equal(a2["used_J"], answers["used_J"]))
        diag["other_readings"][reading] = dict(
            same_table_of_used_bins=same_table,
            largest_relative_change_of_diag_C=float(np.max(np.abs(np.diag(a2["C"]) / np.diag(answers["C"]) - 1.0))) if same_table else None,
            largest_change_of_theta_hat_in_units_of_sqrt_V_tot=float(np.max(np.abs(a2["theta_hat"] - answers["theta_hat"]) / extra["sigma_tot"])),
            largest_change_of_pull=float(np.max(np.abs(a2["pull"] - answers["pull"]))),
            relative_change_of_chi2=float(a2["chi2"] / answers["chi2"] - 1.0),
        )
    np.savez(os.path.join(HERE, "alternatives.npz"), **alt)

    diag["answers"] = dict(
        theta_hat=answers["theta_hat"].tolist(), m=answers["m"].tolist(), pull=answers["pull"].tolist(),
        delivered=answers["delivered"].tolist(), rho=answers["rho"].tolist(),
        sqrt_diag_V_tot=np.sqrt(np.diag(answers["V_tot"])).tolist(),
        sqrt_diag_V_stat=np.sqrt(np.diag(answers["V_stat"])).tolist(),
        sqrt_diag_V_m=np.sqrt(np.diag(answers["V_m"])).tolist(),
        chi2=float(answers["chi2"]), n_fits=int(answers["n_fits"]), m_n_fits=int(answers["m_n_fits"]),
    )
    diag["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "diagnostics.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(diag, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: diag[k] for k in ("bins_Z", "bins_J", "n_statistics", "nu", "fit", "expected_centre",
                                           "other_readings", "A_smallest_eigenvalue", "A_condition_number",
                                           "sqrt_V_tot_over_sqrt_V_stat", "rho_before_the_cap_at_1", "seconds")},
                     indent=1))
    names = diag["parameter_names"]
    print("%-9s %12s %12s %12s %12s %12s %8s %7s" % ("", "theta*", "theta_hat", "m", "sqrtVtot", "delivered", "pull", "rho"))
    for i, nm in enumerate(names):
        print("%-9s %12.4e %12.4e %12.4e %12.4e %12.4e %8.3f %7.3f" % (
            nm, diag["theta_star"][i], answers["theta_hat"][i], answers["m"][i],
            np.sqrt(answers["V_tot"][i, i]), answers["delivered"][i], answers["pull"][i], answers["rho"][i]))


if __name__ == "__main__":
    main()
