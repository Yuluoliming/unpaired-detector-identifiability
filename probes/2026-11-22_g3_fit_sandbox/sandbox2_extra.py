# -*- coding: utf-8 -*-
"""Steps T1, T2 (item 6: the two things the first sandbox could not explain), N (item 7: noise of the model
statistics) and J8 (item 8: kernel world with the J/psi) of run_sandbox2.py.  Sandbox numbers, not results."""
import os

import numpy as np

import g3fit as G
import g3fit2 as G2
import run_sandbox2 as R
from run_sandbox import Timer

TYPES = ("mean mass", "sd of the mass", "mean Q")


def full_sample(fr, theta10):
    """Statistics of the full simulation of world F as it is (all pairs, one sample), theta injected."""
    pd = G2.pseudo_data_Z_parts(fr["full12"](theta10), 1, R.SEED_PARTS)
    return G.flat({"Z": pd["stats"]}, fr["used"])[0]


def proj(a, b, C, rows=None):
    """a^T C^-1 b, optionally on the rows of one kind of statistic only (C is block-diagonal by bin)."""
    w = np.linalg.solve(C, b)
    sel = slice(None) if rows is None else rows
    return float(a[sel] @ w[sel])


# ----------------------------------------------------------------------------- T1: the deficit of kappa_g0
def step_t1():
    fr = R.frame(1.0)
    cols, names, C, sg = fr["cols"], fr["names"], fr["C"], fr["sig"][fr["cols"]]
    Jc, k_star = fr["J"][:, cols], 0.05
    S_fs0 = full_sample(fr, np.zeros(10))
    zero = G2.fit_g3(S_fs0, fr["S0"], Jc, C, sg, fr["stat_fn"])
    t0 = zero["theta_hat"]
    out = {"names": names, "kappa_star": k_star, "zero_injection_theta_hat": t0, "zero_injection_post_err": zero["post_err"],
           "zero_n_fits": zero["n_fits"], "zero_converged": zero["converged"],
           "expected_before_looking": "g0: full simulation responds about 0.94 of the model (first sandbox: 0.941 left over); if the cause "
                                      "is that the full simulation is narrower than the kernel, the model started from the zero-injection "
                                      "fit must respond by the same factor, about (1 + kappa_hat_0)^2", "groups": {}}
    for g in (0, 1):
        p = names.index("kappa_g{}".format(g))
        inj = np.zeros(10)
        inj[p] = k_star
        d_fs = full_sample(fr, inj) - S_fs0                            # response of the full simulation
        d_m = fr["stat_fn"](inj) - fr["S0"]                            # response of the model at zero
        comp = t0.copy()                                               # the same injection on top of the zero-injection fit:
        grp = [i for i, n in enumerate(names) if n.endswith("_g{}".format(g))]
        comp[grp] = t0[grp] * (1.0 + k_star)                           # the layer applied twice scales the shifts of the group ...
        comp[p] = (1.0 + t0[p]) * (1.0 + k_star) - 1.0                 # ... and multiplies the stretches
        d_m0 = fr["stat_fn"](comp) - fr["stat_fn"](t0)                 # response of the model that describes the full simulation
        j = Jc[:, p]
        rec = {"kappa_hat_zero_injection": float(t0[p]), "one_plus_kappa_hat_squared": float((1.0 + t0[p]) ** 2),
               "response_fullsim_over_model_at_zero": proj(j, d_fs, C) / proj(j, d_m, C),
               "response_model_at_zero_fit_over_model_at_zero": proj(j, d_m0, C) / proj(j, d_m, C),
               "response_fullsim_over_model_at_zero_fit": proj(j, d_fs, C) / proj(j, d_m0, C), "by_statistic": {}}
        for i, name in enumerate(TYPES):
            rows = slice(i, None, 3)
            rec["by_statistic"][name] = {"share_of_the_model_response": proj(j, d_m, C, rows) / proj(j, d_m, C),
                                         "fullsim_over_model_at_zero": proj(j, d_fs, C, rows) / proj(j, d_m, C, rows),
                                         "fullsim_over_model_at_zero_fit": proj(j, d_fs, C, rows) / proj(j, d_m0, C, rows)}
        out["groups"]["g{}".format(g)] = rec
        print("g{}: kappa_hat_0 {:+.4f}  (1+k)^2 {:.4f} | full sim / model(0) {:.4f} | model(fit of zero) / model(0) {:.4f} | full sim / model(fit of zero) {:.4f}".format(
            g, rec["kappa_hat_zero_injection"], rec["one_plus_kappa_hat_squared"], rec["response_fullsim_over_model_at_zero"],
            rec["response_model_at_zero_fit_over_model_at_zero"], rec["response_fullsim_over_model_at_zero_fit"]))
        print("    by statistic:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in rec["by_statistic"].items()})
    # shape of the residual about the kernel's centre, per muon: full simulation against one kernel draw
    out["shape_expected_before_looking"] = ("g0: the central 68 per cent of the full simulation narrower than the kernel's by 3 to 6 per cent, "
                                            "tails beyond three such widths more frequent in the full simulation; g1: equal within 2 per cent")
    w, d0 = G.model("Z")["w"], G.model("Z")["pre"]["draws"][0]
    ok = w["rpt"] > 0.0
    samples = {"full simulation": (np.where(ok, w["gpt"] / np.where(ok, w["rpt"], 1.0) - 1.0, np.nan) - G2.CACHE["center_fs"], np.abs(w["eta"])),
               "kernel": (np.where(d0["r"] > -1.5, d0["r"] - d0["center"], np.nan), np.abs(d0["eta"]))}
    out["shape"] = {}
    for g, (lo, hi) in enumerate(((0.0, 1.2), (1.2, 2.4))):
        rec = {}
        for tag, (delta, aeta) in samples.items():
            x = delta[(aeta >= lo) & (aeta < hi) & np.isfinite(delta)]
            q16, q50, q84 = np.percentile(x, [15.865, 50.0, 84.135])
            s68 = 0.5 * (q84 - q16)
            rec[tag] = {"n_muons": int(x.size), "median": float(q50), "half_width_68": float(s68),
                        "sd_within_0.25": float(x[np.abs(x - q50) < 0.25].std()),
                        "fraction_beyond_3_half_widths": float(np.mean(np.abs(x - q50) > 3.0 * s68))}
        rec["ratio_full_simulation_over_kernel"] = {k: rec["full simulation"][k] / rec["kernel"][k]
                                                    for k in ("half_width_68", "sd_within_0.25", "fraction_beyond_3_half_widths")}
        out["shape"]["g{}".format(g)] = rec
        print("shape g{}:".format(g), {k: round(v, 4) for k, v in rec["ratio_full_simulation_over_kernel"].items()},
              "medians", round(rec["full simulation"]["median"], 5), round(rec["kernel"]["median"], 5))
    R.write("T1", out)


# ----------------------------------------------------------------------------- T2: d moving when J is recomputed
def trace_one(fr, theta_star10):
    """Fit the full-simulation sample with J kept and with J recomputed at the first theta_hat; say which column
    of J and which kind of statistic carries the difference."""
    cols, names, C, sg = fr["cols"], fr["names"], fr["C"], fr["sig"][fr["cols"]]
    J0, S_obs = fr["J"][:, cols], full_sample(fr, theta_star10)
    A = G2.fit_g3(S_obs, fr["S0"], J0, C, sg, fr["stat_fn"])
    B = G2.fit_g3(S_obs, fr["S0"], J0, C, sg, fr["stat_fn"], fr["jac_fn"], True)
    J1, err = B["J"], A["post_err"]
    r = S_obs - fr["stat_fn"](A["theta_hat"])                          # residual where the kept-J fit stops
    w = np.linalg.solve(C, r)
    g = np.array([[(J1 - J0)[i::3, p] @ w[i::3] for i in range(3)] for p in range(len(cols))])   # (column, statistic)
    pred = B["post_cov"] @ g.sum(axis=1)
    rec = {"theta_star": theta_star10, "kept_J": A["theta_hat"], "recomputed_J": B["theta_hat"], "post_err": err,
           "move_in_errors": (B["theta_hat"] - A["theta_hat"]) / err, "predicted_move_in_errors": pred / err,
           "n_fits": [A["n_fits"], B["n_fits"]], "converged": [A["converged"], B["converged"]],
           "first_theta_hat": A["path"][0]["theta_hat"], "chi2": [A["chi2"], B["chi2"]], "contributions": {}}
    for q in ("d_g0", "d_g1"):
        row = B["post_cov"][names.index(q)]
        c = row[:, None] * g / err[names.index(q)]                     # move of q, in its errors, by (column of J, statistic)
        top = sorted(((float(c[p, i]), names[p], TYPES[i]) for p in range(len(cols)) for i in range(3)), key=lambda v: -abs(v[0]))[:4]
        rec["contributions"][q] = {"by_statistic": {TYPES[i]: float(c[:, i].sum()) for i in range(3)},
                                   "by_column": {names[p]: float(c[p].sum()) for p in range(len(cols))}, "largest": top}
    # relative change of the derivatives themselves, per column, in the metric of C
    rec["J_change_rel"] = [float(np.sqrt(proj(J1[:, p] - J0[:, p], J1[:, p] - J0[:, p], C) / proj(J0[:, p], J0[:, p], C))) for p in range(len(cols))]
    return rec


def step_t2(follow):
    G2.set_mode(bool(follow), "reconstructed" if follow else "generator")
    fr = R.frame(1.0)
    names = fr["names"]
    out = {"model_bins_follow_theta": bool(follow), "names": names,
           "expected_before_looking": "no firm expectation.  First sandbox (frozen bins, other seed): d ended -0.47 and -0.33 posterior errors "
                                      "from the kept-J fit in the kappa = +0.05 sample, within 0.1 in the zero-injection sample.  If it is the "
                                      "noise of the derivatives it should not come back with the same sign and size under a new seed.", "samples": {}}
    kap = np.zeros(10)
    kap[[names.index("kappa_g0"), names.index("kappa_g1")]] = 0.05
    for tag, ts in (("kappa_0.05", kap), ("zero", np.zeros(10))):
        rec = trace_one(fr, ts)
        out["samples"][tag] = rec
        print(tag, "move in errors", np.round(rec["move_in_errors"], 2))
        print(tag, "predicted     ", np.round(rec["predicted_move_in_errors"], 2), "fits", rec["n_fits"], rec["converged"])
        for q in ("d_g0", "d_g1"):
            print("   ", q, {k: round(v, 2) for k, v in rec["contributions"][q]["by_statistic"].items()}, "largest", [(round(a, 2), b, c) for a, b, c in rec["contributions"][q]["largest"]])
        print("    J change per column (relative):", np.round(rec["J_change_rel"], 3))
    R.write("T2_follow" if follow else "T2_frozen", out)


# ----------------------------------------------------------------------------- N: noise of the model statistics S0
def step_n():
    fr = R.frame(1.0)
    cols, names, sg = fr["cols"], fr["names"], fr["sig"][fr["cols"]]
    Jc = fr["J"][:, cols]
    out = {"names": names, "model_sample": {"generator_pairs": int(G.model("Z")["w"]["n"]), "draws_per_pair": G.model("Z")["n_rep"]},
           "limit": "error increase below 10 per cent: extra variance below 0.21 of the posterior variance", "sizes": {}}
    for size in (1.0, "data"):
        used = G2.bins_table("Z", size)
        if not np.array_equal(used["Z"], fr["used"]["Z"]):
            raise RuntimeError("the table differs between the sizes")
        C = G2.covariance2(used, size)
        vp = G.fit(fr["S0"], fr["S0"], Jc, C, sg, model_dev=G2.noise_rows(used, "pairs"))
        vd = G.fit(fr["S0"], fr["S0"], Jc, C, sg, model_dev=G2.noise_rows(used, "draws"))
        var = vp["post_err"] ** 2
        v_all, v_draw = np.diag(vp["cov_model"]) / var, np.diag(vd["cov_model"]) / var
        v_gen = np.clip(v_all - v_draw, 0.0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            k_need = np.where(v_gen < 0.21, 16.0 * v_draw / (0.21 - v_gen), np.inf)
        rec = {"post_err": vp["post_err"], "factor_all_model_noise": np.sqrt(1.0 + v_all), "factor_draws_only": np.sqrt(1.0 + v_draw),
               "extra_variance_all": v_all, "extra_variance_draws": v_draw, "extra_variance_generator_pairs": v_gen,
               "pairs_needed_with_16_draws_times_present": v_all / 0.21, "pairs_needed_with_infinite_draws_times_present": v_gen / 0.21,
               "draws_needed_with_present_pairs": k_need}
        out["sizes"][str(size)] = rec
        print("size", size)
        for k in ("post_err", "factor_all_model_noise", "factor_draws_only", "pairs_needed_with_16_draws_times_present",
                  "pairs_needed_with_infinite_draws_times_present", "draws_needed_with_present_pairs"):
            print("  %-48s" % k, np.array2string(np.asarray(rec[k]), precision=3, max_line_width=200))
    R.write("N", out)


# ----------------------------------------------------------------------------- J8: kernel world with the J/psi, eps free
N_DRAW_J = 30        # kernel draws per pair in one J/psi pseudo-experiment (fixed before the run; the model has 300)


def step_j8(inj, n_pe):
    """Twelve parameters.  Z: kernel world as in step K.  J/psi: the SAME generator pairs as the model, every
    pair once, new symmetry copies and new kernel draws (N_DRAW_J per pair).  zero must be run first: it fixes
    the J/psi bins and their effective pairs, and with them the posterior errors that size the eps injections."""
    R.start("ZJ")
    names, sig = G.names(), G.prior_sigma()
    bz, bj = G2.baseline2("Z"), G2.baseline2("J")
    tab = os.path.join(R.PARTS, "J8_table.npz")
    seed_i = ("zero", "eps_g0", "eps_g1").index(inj)
    ts = np.zeros(12)
    if inj != "zero":
        with np.load(tab) as z:
            ts[names.index(inj)] = 3.0 * z["post_err"][names.index(inj)]
    with Timer("pseudo-data J/psi ({} pseudo-experiments, {} draws per pair, same pairs)".format(n_pe, N_DRAW_J)):
        pj = G2.pseudo_data_kernel("J", ts, n_pe, R.SEED_J + 10000 * seed_i, n_draw=N_DRAW_J, resample=False)
    with Timer("pseudo_data_Z_kernel ({} pseudo-experiments)".format(n_pe)):
        pz = G2.pseudo_data_Z_kernel(ts, n_pe, R.SEED_K + 1000 * (20 + seed_i))
    if inj == "zero":
        n_eff = np.nanmean(pj["pairs_bin"], axis=0)
        with np.errstate(invalid="ignore"):
            mj = (n_eff >= G.fsh().N_MIN) & np.isfinite(bj["cov_pair"]).all(axis=(1, 2))
        np.savez(tab, n_eff=n_eff, mask=mj, post_err=np.zeros(12))
    with np.load(tab) as z:
        n_eff, mj = z["n_eff"], z["mask"]
    used = {"Z": G2.bins_table("Z", 1.0)["Z"], "J": mj}
    idx = np.flatnonzero(mj)
    CJ = np.zeros((3 * idx.size, 3 * idx.size))
    for a, bi in enumerate(idx):
        CJ[3 * a:3 * a + 3, 3 * a:3 * a + 3] = bj["cov_pair"][bi] / n_eff[bi]
    C = G.sla.block_diag(G2.covariance2({"Z": used["Z"]}, 1.0), CJ)
    S0 = G2.statistics2(None, used)
    for res in "ZJ":
        R.jac_disk2(res)
    J = G2.jacobian2(None, used)
    dz, dj = G2.noise_rows({"Z": used["Z"]}, "draws"), G2.noise_rows({"J": used["J"]}, "draws")
    D = np.vstack([np.hstack([dz, np.zeros((dz.shape[0], dj.shape[1]))]), np.hstack([np.zeros((dj.shape[0], dz.shape[1])), dj])])
    plain = G.fit(S0, S0, J, C, sig, model_dev=D)
    if inj == "zero":
        np.savez(tab, n_eff=n_eff, mask=mj, post_err=plain["post_err"])

    def stat_fn(t):
        with Timer("statistics2 Z and J/psi (one evaluation)"):
            return G2.statistics2(t, used)

    Sb = np.hstack([G.flat({"Z": pz["stats"]}, {"Z": used["Z"]}), G.flat({"J": pj["stats"]}, {"J": used["J"]})])
    fits = []
    for s in Sb:
        with Timer("fit_g3, twelve parameters (one pseudo-experiment)"):
            fits.append(G2.fit_g3(s, S0, J, C, sig, stat_fn))
    th, th1 = np.array([r["theta_hat"] for r in fits]), np.array([r["path"][0]["theta_hat"] for r in fits])
    sigma, m = fits[0]["post_err"], G2.expected_centre(fits[0], ts)
    conv, nz = np.array([r["converged"] for r in fits]), 3 * int(used["Z"].sum())
    var = (Sb.var(axis=0, ddof=1) / np.diag(C))[nz:].reshape(-1, 3).mean(axis=0)
    out = {"injection": inj, "names": names, "theta_star": ts, "n_pe": n_pe, "n_draw_J": N_DRAW_J, "post_err": sigma, "prior": sig,
           "expected_centre": m, "prior_shift_in_errors": (m - ts) / sigma, "n_fits": [r["n_fits"] for r in fits],
           "not_converged": [int(i) for i in np.flatnonzero(~conv)], "theta_hat": th, "chi2": [r["chi2"] for r in fits],
           "p_fixed_truth": [r["p_value_fixed_truth"] for r in fits], "n_stat": fits[0]["n_stat"], "post_cov": fits[0]["post_cov"],
           "info": fits[0]["info"], "cov_model_draws": plain["cov_model"], "J_bins_used": int(mj.sum()),
           "J_effective_pair_draws_used": float(n_eff[mj].sum()), "variance_of_J_statistics_over_C": [float(v) for v in var],
           "all": R.pull_block(th, m, sigma, ts), "first_fit": R.pull_block(th1, m, sigma, ts),
           "expected_before_looking": "pull sd 0.75 to 1.25.  Mean pulls: the model's own draws (16 for the Z, 300 for the J/psi) are one common "
                                      "offset; for the J/psi-driven parameters it is about sqrt(30/300) = 0.3 posterior errors, so single mean "
                                      "pulls beyond 0.42 are expected there; the sum over parameters with the draw noise included should be a "
                                      "chi-square with 12 degrees of freedom."}
    print(inj, "post_err ", np.array2string(sigma, precision=2))
    print(inj, "pull mean", np.round(out["all"]["pull_mean"], 2))
    print(inj, "pull sd  ", np.round(out["all"]["pull_sd"], 2), "fits", np.bincount(out["n_fits"]), "not converged", out["not_converged"])
    print(inj, "prior shift", np.round(out["prior_shift_in_errors"], 3), "J variance ratio", np.round(var, 2))
    R.write("K12_" + inj, out)


def steps(a):
    return {"T1": step_t1, "T2": lambda: step_t2(int(a.inj) if a.inj in ("0", "1") else 1), "N": step_n,
            "J8": lambda: step_j8(a.inj, a.n_pe)}
