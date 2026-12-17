# -*- coding: utf-8 -*-
"""Sandbox checks of task_book\\G3_payload\\g3fit2.py.  Every number written here is a sandbox number, not a result.

Run: python -B run_sandbox2.py --step <S | M1 | K | K_sum | P | P_sum | T1 | T2 | N | J8 | report> [--inj name] ...
Each step writes parts2\\<step>.json; "report" joins them into sandbox_report_2.json.
Seeds (none used by a formal run, none used by the first sandbox): model side 62311001; kernel-world Z
64312000 + 1000 x (index of the injection); cut of world F into parts 66313001; kernel-world J/psi
68314000 + 1000 x index; self-test 62310001 (default of g3fit2).
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
PARTS = os.path.join(HERE, "parts2")
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
import g3fit as G  # noqa: E402
import g3fit2 as G2  # noqa: E402
import taskkit as T  # noqa: E402
from run_sandbox import Timer, TIMES, peak_mb  # noqa: E402  (timer and memory helpers of the first sandbox)

SEED_MODEL, SEED_K, SEED_PARTS, SEED_J = 62311001, 64312000, 66313001, 68314000
N_PE, N_PARTS = 50, 10
KINDS = ("a", "kappa", "c", "s", "d")


def write(step, out):
    os.makedirs(PARTS, exist_ok=True)
    out.update({"step": step, "label": "sandbox, not a result", "times_s": TIMES, "peak_memory_mb": peak_mb(),
                "seeds": {"model": SEED_MODEL, "kernel_world_Z": SEED_K, "parts": SEED_PARTS, "kernel_world_J": SEED_J}})
    T.write_json(os.path.join(PARTS, step + ".json"), out)
    print("written parts2/{}.json  peak memory {} MB".format(step, out["peak_memory_mb"]))
    print("times", {k: (len(v), round(float(np.mean(v)), 2)) for k, v in TIMES.items()})


def start(res_list="Z"):
    with Timer("setup (load frozen fsh2)"):
        G2.setup(SEED_MODEL)
    if not G.check_inputs():
        raise RuntimeError("an input of fsh2 does not have the recorded sha256")
    for res in res_list:
        with Timer("world + kernel draws {} (fsh2.prepare)".format(res)):
            G.model(res)
        with Timer("second pass over the draws {} (reconstructed eta, phi bin, class)".format(res)):
            G2.extra(res)


def jac_disk2(res, theta=None, cols=None):
    """Derivatives of one resonance at theta (all bins) from parts2\\jac2_*.npz, computed and saved when absent."""
    t = G.theta_array(theta)
    cols = tuple(range(12)) if cols is None else tuple(cols)
    key = (G2.mode(), "jac", res, tuple(float(v) for v in t), cols)
    tag = hashlib.sha256(t.tobytes() + repr((G2.mode(), cols)).encode()).hexdigest()[:12]
    path = os.path.join(PARTS, "jac2_{}_{}_{}.npz".format(res, SEED_MODEL, tag))
    if key in G2.CACHE:
        return
    if os.path.exists(path):
        with np.load(path) as z:
            G2.CACHE[key] = (z["jac"], z["dev"])
        return
    with Timer("jacobian2 {} ({} evaluations, follow={})".format(res, 2 * len(cols), G2.mode()[0])):
        G2.jacobian2(t, G2.bins_table(res, "data"), cols)
    os.makedirs(PARTS, exist_ok=True)
    np.savez(path, jac=G2.CACHE[key][0], dev=G2.CACHE[key][1], theta=t)


def frame(size, res_list="Z"):
    """Masks, S0, J, C at the given size, priors, the ten fitted parameters, the plain posterior error."""
    start(res_list)
    with Timer("baseline2 Z (theta = 0: all draws once, then every draw alone)"):
        G2.baseline2("Z")
    used = G2.bins_table("Z", size)
    S0 = G2.statistics2(None, used)
    jac_disk2("Z")
    J, dev = G2.jacobian2(None, used, with_dev=True)
    C, sig, cols = G2.covariance2(used, size), G.prior_sigma(), G.columns(KINDS)
    plain = G.fit(S0, S0, J[:, cols], C, sig[cols], model_dev=G2.noise_rows(used, "draws"))
    fr = {"used": used, "S0": S0, "J": J, "dev": dev, "C": C, "sig": sig, "cols": cols, "plain": plain,
          "err0": plain["post_err"], "names": [G.names()[i] for i in cols], "size": size}

    def full12(t10):
        t = np.zeros(12)
        t[cols] = t10
        return t

    def stat_fn(t10):
        with Timer("statistics2 (theta != 0, one evaluation, bins follow theta)"):
            return G2.statistics2(full12(t10), used)

    def jac_fn(t10):
        with Timer("jacobian2 at theta_hat (20 evaluations)"):
            return G2.jacobian2(full12(t10), used, cols)[:, cols]

    fr.update({"full12": full12, "stat_fn": stat_fn, "jac_fn": jac_fn})
    return fr


def injection(fr, inj):
    """theta_star (ten parameters): zero, or +3 plain posterior errors of the named parameter."""
    ts = np.zeros(len(fr["cols"]))
    if inj != "zero":
        ts[fr["names"].index(inj)] = 3.0 * fr["err0"][fr["names"].index(inj)]
    return ts


# ----------------------------------------------------------------------------- S, M1
def step_s():
    with Timer("self_test of g3fit2"):
        st = G2.self_test()
    for k, v in st.items():
        print(k, v)
    write("S", {"self_test": st})


def compare_stats(a, b, err):
    fin = np.isfinite(a) & np.isfinite(b)
    return {"n_compared": int(fin.sum()), "same_finite_pattern": bool(np.array_equal(np.isfinite(a), np.isfinite(b))),
            "max_abs_diff": float(np.max(np.abs(a[fin] - b[fin]))),
            "max_diff_in_stat_errors": float(np.nanmax(np.abs(a - b)[fin] / err[fin]))}


def response_ratio(J_old, J_new, C):
    """Per parameter: (J_old^T C^-1 J_new) / (J_old^T C^-1 J_old), the response of the new derivatives along the old."""
    CiJ = np.linalg.solve(C, J_old)
    return np.einsum("ip,ip->p", CiJ, J_new) / np.einsum("ip,ip->p", CiJ, J_old)


def step_m1():
    """Item 1: bins that follow theta.  Known answers at theta = 0, cost, change of the derivatives, the table."""
    start("ZJ")
    f, out = G.fsh(), {"expected_before_looking": {
        "theta0_generator_class": "statistics equal fsh2's to rounding (relative 1e-12), no pair in a different bin",
        "theta0_reconstructed_class": "below 0.1 statistical errors (size of world F) in every bin",
        "two_group_loop_against_fsh2_four_group": "response ratios within 2 per cent of 1 (noise of the derivatives)",
        "response_new_over_old": {"a": [0.971, 0.979], "kappa": [0.988, 0.958], "c": [0.971, 0.972], "s": [0.981, 0.965],
                                  "d": [0.982, 0.983], "tolerance": 0.015,
                                  "from": "first sandbox, check D: one-step observed bins over one-step baseline bins"}}}
    for res in "ZJ":
        ref = G.baseline(res)                                        # fsh2.sums on fsh2's own bins
        n, rec = G.model(res)["w"]["n"], {}
        par0 = f.par_zero()
        diff_gen = diff_rec = n_sel = 0
        for k, d in enumerate(G.model(res)["pre"]["draws"]):
            G2.set_mode(True, "generator")
            bg = G2.model_bins(res, k, par0)
            G2.set_mode(True, "reconstructed")
            br = G2.model_bins(res, k, par0)
            good = d["r"] > -1.0
            sel = (d["bin"] >= 0) & good[:n] & good[n:]              # what fsh2.sums would use
            diff_gen += int(np.count_nonzero((bg != d["bin"]) & (sel | (bg >= 0))))
            diff_rec += int(np.count_nonzero((br != d["bin"]) & (sel | (br >= 0))))
            n_sel += int(sel.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.sqrt(np.einsum("bii->bi", ref["cov_pair"]) / ref["weight_bin"][:, None])
        for cls in ("generator", "reconstructed"):
            G2.set_mode(True, cls)
            with Timer("baseline2 {} (follow, class {})".format(res, cls)):
                b2 = G2.baseline2(res)
            with np.errstate(divide="ignore", invalid="ignore"):
                rec[cls] = compare_stats(b2["stats"], ref["stats"], err)
        rec.update({"pair_draws_selected": n_sel, "pair_draws_in_another_bin_generator_class": diff_gen,
                    "pair_draws_in_another_bin_reconstructed_class": diff_rec})
        out["theta0_" + res] = rec
        print(res, rec)
    # cost of one evaluation, Z, at a theta away from zero
    t = G.theta_array({"a_g0": 1.0e-4, "kappa_g1": 0.01})
    for follow, cls in ((False, "generator"), (True, "reconstructed")):
        G2.set_mode(follow, cls)
        for _ in range(3):
            with Timer("sums2 Z, one evaluation, follow={}".format(follow)):
                G2.sums2("Z", t)
    with Timer("sums2 J/psi, one evaluation, follow=True"):
        G2.sums2("J", t)
    # derivatives, Z: fsh2's four-group routine, the two-group loop on the same (frozen) bins, and the new bins
    G2.set_mode(True, "reconstructed")
    used = G2.bins_table("Z", 1.0)
    C = G2.covariance2(used, 1.0)
    with Timer("fsh2.jacobian Z (48 evaluations, frozen bins)"):
        J4 = G.jacobian(None, "Z", used)
    G2.set_mode(False, "generator")
    jac_disk2("Z")
    J2, dev2 = G2.jacobian2(None, used, with_dev=True)
    G2.set_mode(True, "reconstructed")
    jac_disk2("Z")
    Jn, devn = G2.jacobian2(None, used, with_dev=True)
    sig, cols = G.prior_sigma(), G.columns(KINDS)
    out["names"] = G.names()
    out["response_two_group_over_four_group_frozen_bins"] = response_ratio(J4, J2, C)
    out["response_new_over_old"] = response_ratio(J2, Jn, C)
    for tag, (J, dev) in (("frozen_bins", (J2, dev2)), ("bins_follow_theta", (Jn, devn))):
        F, N = G.information(J[:, cols], C, dev[:, :, cols])
        out["noise_share_" + tag] = np.diag(N) / np.diag(F)
        out["post_err_world_F_" + tag] = G.fit(C[0] * 0, C[0] * 0, J[:, cols], C, sig[cols])["post_err"]
    out["post_err_world_F_fsh2_four_group"] = G.fit(C[0] * 0, C[0] * 0, J4[:, cols], C, sig[cols])["post_err"]
    print("two-group / four-group:", np.round(out["response_two_group_over_four_group_frozen_bins"], 4))
    print("new / old:", np.round(out["response_new_over_old"], 4))
    print("noise share frozen:", np.round(out["noise_share_frozen_bins"], 4), "follow:", np.round(out["noise_share_bins_follow_theta"], 4))
    print("post err frozen:", out["post_err_world_F_frozen_bins"], "follow:", out["post_err_world_F_bins_follow_theta"])
    # the table of used bins
    table = {}
    for res, sizes in (("Z", ("data", 1.0, 0.1)), ("J", ("data",))):
        for size in sizes:
            msk = G2.bins_table(res, size)[res]
            table["{}|{}".format(res, size)] = {"n_used": int(msk.sum()), "bins": np.flatnonzero(msk),
                                                "fewest_expected_pairs": float(G2.pairs_per_bin2(res, size)[msk].min())}
            print("table", res, size, int(msk.sum()), table["{}|{}".format(res, size)]["fewest_expected_pairs"])
    table["rule"] = "at theta = 0: at least 100 expected pairs in the fitted sample and a finite covariance; fixed for every theta"
    T.write_json(os.path.join(PARTS, "bins_table.json"), table)
    out["table"] = {k: (v if isinstance(v, str) else {"n_used": v["n_used"], "fewest_expected_pairs": v["fewest_expected_pairs"]})
                    for k, v in table.items()}
    out["same_table_data_and_world_F"] = bool(np.array_equal(G2.bins_table("Z", "data")["Z"], G2.bins_table("Z", 1.0)["Z"]))
    write("M1", out)


# ----------------------------------------------------------------------------- item 4: kernel world
def pull_block(theta, m, sigma, ts):
    pull = (theta - m) / sigma
    return {"pull_mean": pull.mean(axis=0), "pull_sd": pull.std(axis=0, ddof=1), "cover68": (np.abs(pull) < 1.0).mean(axis=0),
            "cover95": (np.abs(pull) < 1.96).mean(axis=0), "mean": theta.mean(axis=0), "sd": theta.std(axis=0, ddof=1),
            "pull_naive_mean": ((theta - ts) / sigma).mean(axis=0)}


def step_k(inj, n_pe, size=1.0):
    """Kernel world, Z only, ten parameters (eps fixed at zero), one injection.  size: pairs per pseudo-experiment
    as a fraction of world F (1.0 in item 4; 0.1 only to look at the small-sample bias of the sd statistic)."""
    fr = frame(size)
    ts, cols, sg = injection(fr, inj), fr["cols"], fr["sig"][fr["cols"]]
    Jc = fr["J"][:, cols]
    seed = SEED_K + 1000 * (["zero"] + fr["names"]).index(inj) + (0 if size == 1.0 else 50000)
    n_pairs = None if size == 1.0 else int(round(size * G.model("Z")["w"]["n"]))
    with Timer("pseudo_data_Z_kernel ({} pseudo-experiments of {} pairs)".format(n_pe, n_pairs or 385185)):
        pd = G2.pseudo_data_Z_kernel(fr["full12"](ts), n_pe, seed, n_pairs)
    Sb = G.flat({"Z": pd["stats"]}, fr["used"])
    fits = []
    for s in Sb:
        with Timer("fit_g3 (one pseudo-experiment)"):
            fits.append(G2.fit_g3(s, fr["S0"], Jc, fr["C"], sg, fr["stat_fn"]))
    th, th1 = np.array([r["theta_hat"] for r in fits]), np.array([r["path"][0]["theta_hat"] for r in fits])
    sigma, m = fits[0]["post_err"], G2.expected_centre(fits[0], ts)
    conv = np.array([r["converged"] for r in fits])
    out = {"injection": inj, "names": fr["names"], "theta_star": ts, "seed": seed, "n_pe": n_pe, "post_err": sigma,
           "expected_centre": m, "prior_shift_in_errors": (m - ts) / sigma, "n_fits": [r["n_fits"] for r in fits],
           "not_converged": [int(i) for i in np.flatnonzero(~conv)], "theta_hat": th, "theta_hat_first_fit": th1,
           "chi2": [r["chi2"] for r in fits], "p_fixed_truth": [r["p_value_fixed_truth"] for r in fits],
           "n_stat": fits[0]["n_stat"], "post_cov": fits[0]["post_cov"], "info": fits[0]["info"],
           "cov_model_draws": fr["plain"]["cov_model"], "pairs_in_used_bins_mean": float(pd["pairs_bin"][:, fr["used"]["Z"]].sum(axis=1).mean()),
           "variance_of_statistics_over_C": [float(v) for v in (Sb.var(axis=0, ddof=1) / np.diag(fr["C"])).reshape(-1, 3).mean(axis=0)],
           "all": pull_block(th, m, sigma, ts), "converged_only": pull_block(th[conv], m, sigma, ts) if conv.any() else None,
           "first_fit": pull_block(th1, m, sigma, ts)}
    print(inj, "pull mean", np.round(out["all"]["pull_mean"], 2))
    print(inj, "pull sd  ", np.round(out["all"]["pull_sd"], 2), "fits", np.bincount(out["n_fits"]), "not converged", out["not_converged"])
    print(inj, "first-fit pull mean", np.round(out["first_fit"]["pull_mean"], 2), "prior shift", np.round(out["prior_shift_in_errors"], 3))
    out["pairs_per_pseudo_experiment"] = n_pairs or int(G.model("Z")["w"]["n"])
    write(("K_" if size == 1.0 else "Ksmall_") + inj, out)


def chi2_of_means(rec, with_draw_noise):
    """n (mean - m)^T V^-1 (mean - m) with V the covariance of theta_hat for a fixed truth (Sigma F Sigma),
    optionally plus n times the covariance of the common offset from the model's finite number of draws."""
    n, d = rec["n_pe"], np.array(rec["all"]["mean"]) - np.array(rec["expected_centre"])
    cov, F = np.array(rec["post_cov"]), np.array(rec["info"])
    V = cov @ F @ cov / n + (np.array(rec["cov_model_draws"]) if with_draw_noise else 0.0)
    return float(d @ np.linalg.solve(V, d))


def step_k_sum():
    from scipy import stats as sps
    out = {"expected_before_looking": {
        "correct_procedure": "mean pull of 50 within +-0.42 (99.7 per cent for one test); sd within 0.75 to 1.25",
        "my_prediction": "the model has 16 draws per pair; that noise is one offset common to all pseudo-experiments, "
                         "about 0.1 to 0.17 posterior errors for a, kappa, d and about 0.25 for c, s (1/sqrt(16)); so some "
                         "mean pulls of c, s may pass 0.42 and the sum of (mean pull x sqrt(50))^2 at zero injection is "
                         "expected near 28, not 10"}, "runs": {}}
    for name in sorted(os.listdir(PARTS)):
        if name.startswith(("K_", "K12_")) and name.endswith(".json") and name != "K_sum.json":
            r = T.load_json(os.path.join(PARTS, name))
            r["injection"] = name[:-5].replace("K12_", "twelve|").replace("K_", "")
            pm, n = np.array(r["all"]["pull_mean"]), r["n_pe"]
            rec = {k: r[k] for k in ("names", "theta_star", "post_err", "prior_shift_in_errors", "not_converged", "n_pe")}
            rec.update({k: r["all"][k] for k in ("pull_mean", "pull_sd", "cover68", "cover95", "pull_naive_mean")})
            rec.update({"first_fit_pull_mean": r["first_fit"]["pull_mean"], "n_fits_histogram": np.bincount(r["n_fits"], minlength=6),
                        "sum_of_squares_naive": float(np.sum((pm * np.sqrt(n)) ** 2)),
                        "chi2_means": chi2_of_means(r, False), "chi2_means_with_draw_noise": chi2_of_means(r, True),
                        "offset_sd_from_draws_in_errors": np.sqrt(np.diag(np.array(r["cov_model_draws"]))) / np.array(r["post_err"]),
                        "chi2_mean_of_fits": float(np.mean(r["chi2"])), "n_stat": r["n_stat"],
                        "ks_p_of_p_values": float(sps.kstest(r["p_fixed_truth"], "uniform").pvalue),
                        "variance_of_statistics_over_C": r.get("variance_of_statistics_over_C", r.get("variance_of_J_statistics_over_C"))})
            for k in ("sum_of_squares_naive", "chi2_means", "chi2_means_with_draw_noise"):
                rec["p_" + k] = float(sps.chi2.sf(rec[k], len(pm)))
            out["runs"][r["injection"]] = rec
            inj = np.flatnonzero(np.array(r["theta_star"]))
            print("{:9s} mean {} sd {} | own: mean {:+.2f} sd {:.2f} c68 {:.2f} c95 {:.2f} | chi2 naive {:.1f}, cov {:.1f}, +draws {:.1f} | not conv {}".format(
                r["injection"], np.round(pm, 2), np.round(rec["pull_sd"], 2), *(float(np.array(rec[k])[inj[0]]) if inj.size else float("nan")
                                                                                for k in ("pull_mean", "pull_sd", "cover68", "cover95")),
                rec["sum_of_squares_naive"], rec["chi2_means"], rec["chi2_means_with_draw_noise"], len(r["not_converged"])))
    write("K_sum", out)


# ----------------------------------------------------------------------------- item 5: disjoint parts of the full simulation
def step_p(inj, parts):
    fr = frame(1.0 / N_PARTS)
    ts, cols, sg = injection(fr, inj), fr["cols"], fr["sig"][fr["cols"]]
    Jc, recompute = fr["J"][:, cols], bool(np.any(np.abs(ts) > sg))
    with Timer("pseudo_data_Z_parts ({} parts)".format(N_PARTS)):
        pd = G2.pseudo_data_Z_parts(fr["full12"](ts), N_PARTS, SEED_PARTS)
    Sb = G.flat({"Z": pd["stats"]}, fr["used"])
    path = os.path.join(PARTS, "P_{}.json".format(inj))
    plain, new = G.fit(fr["S0"], fr["S0"], Jc, fr["C"], sg), {}
    out = {"parts": new}
    out.update({"injection": inj, "names": fr["names"], "theta_star": ts, "post_err_plain": fr["err0"], "prior": sg,
                "expected_centre_plain": G2.expected_centre(plain, ts), "J_recomputed_at_first_theta_hat": recompute,
                "bins_used": int(fr["used"]["Z"].sum()), "n_stat": int(fr["S0"].size),
                "pairs_in_used_bins": pd["pairs_bin"][:, fr["used"]["Z"]].sum(axis=1),
                "fewest_pairs_in_a_used_bin": float(pd["pairs_bin"][:, fr["used"]["Z"]].min())})
    for i in parts:
        with Timer("fit_g3 (one part{})".format(", J recomputed once" if recompute else "")):
            r = G2.fit_g3(Sb[i], fr["S0"], Jc, fr["C"], sg, fr["stat_fn"], fr["jac_fn"], recompute)
        out["parts"][str(i)] = {"theta_hat": r["theta_hat"], "theta_hat_first_fit": r["path"][0]["theta_hat"], "post_err": r["post_err"],
                                "expected_centre": G2.expected_centre(r, ts), "n_fits": r["n_fits"], "converged": r["converged"],
                                "chi2": r["chi2"], "n_stat": r["n_stat"], "n_dropped": r["n_dropped"]}
        print(inj, "part", i, "fits", r["n_fits"], "converged", r["converged"], "theta", np.round(r["theta_hat"], 5))
    if os.path.exists(path):                                             # parts fitted by an earlier or a parallel call are kept
        old = T.load_json(path)["parts"]
        old.update(T.plain(new))
        out["parts"] = old
    write("P_" + inj, out)


def step_p_sum():
    zero = T.load_json(os.path.join(PARTS, "P_zero.json"))
    names = zero["names"]
    get = lambda r, key: np.array([r["parts"][str(i)][key] for i in range(N_PARTS)])  # noqa: E731
    tz, ez = get(zero, "theta_hat"), np.array(zero["post_err_plain"])
    mean, err = tz.mean(axis=0), tz.std(axis=0, ddof=1) / np.sqrt(N_PARTS)
    out = {"names": names, "zero": {"mean": mean, "error_from_the_parts": err, "mean_over_error": mean / err,
                                    "sd_of_parts_over_posterior_error": tz.std(axis=0, ddof=1) / ez,
                                    "posterior_error_one_part": ez, "not_converged": [i for i in range(N_PARTS) if not zero["parts"][str(i)]["converged"]],
                                    "chi2_per_part": get(zero, "chi2"), "n_stat": zero["n_stat"], "bins_used": zero["bins_used"],
                                    "first_fit_mean": get(zero, "theta_hat_first_fit").mean(axis=0)}, "injections": {}}
    print("zero: mean/err", np.round(mean / err, 2), "sd/post", np.round(out["zero"]["sd_of_parts_over_posterior_error"], 2))
    for p, name in enumerate(names):
        path = os.path.join(PARTS, "P_{}.json".format(name))
        if not os.path.exists(path):
            continue
        r = T.load_json(path)
        if len(r["parts"]) < N_PARTS:
            print(name, "incomplete:", sorted(r["parts"]))
            continue
        ts = np.array(r["theta_star"])
        d, d1 = get(r, "theta_hat") - tz, get(r, "theta_hat_first_fit") - get(zero, "theta_hat_first_fit")
        oth = [i for i in range(len(names)) if i != p]
        m_exp = get(r, "expected_centre").mean(axis=0)                     # what the prior makes of theta_star, all parameters
        sh = (d.mean(axis=0) - m_exp)[oth] / (d.std(axis=0, ddof=1)[oth] / np.sqrt(N_PARTS))
        rec = {"injected": float(ts[p]), "injected_over_prior": float(ts[p] / r["prior"][p]),
               "recovered_minus_zero_over_injected": float(d[:, p].mean() / ts[p]),
               "error_from_the_parts": float(d[:, p].std(ddof=1) / np.sqrt(N_PARTS) / ts[p]),
               "prior_alone_plain": float(r["expected_centre_plain"][p] / ts[p]),
               "prior_alone_fits": float(get(r, "expected_centre")[:, p].mean() / ts[p]),
               "first_fit_only": float(d1[:, p].mean() / ts[p]), "J_recomputed": r["J_recomputed_at_first_theta_hat"],
               "n_fits": get(r, "n_fits"), "not_converged": [i for i in range(N_PARTS) if not r["parts"][str(i)]["converged"]],
               "others_shift_in_posterior_errors": d.mean(axis=0)[oth] / ez[oth],
               "others_shift_minus_expected_in_posterior_errors": (d.mean(axis=0) - m_exp)[oth] / ez[oth],
               "largest_other_in_posterior_errors": float(np.max(np.abs((d.mean(axis=0) - m_exp)[oth] / ez[oth]))),
               "largest_other_shift_over_its_error": float(sh[np.argmax(np.abs(sh))]), "which_other": names[oth[int(np.argmax(np.abs(sh)))]]}
        rec["ratio_over_prior_alone"] = rec["recovered_minus_zero_over_injected"] / rec["prior_alone_fits"]
        out["injections"][name] = rec
        print("{:9s} inj {:.3e} ({:.2f} prior) rec/inj {:.3f} +- {:.3f} | prior alone {:.3f} ({:.3f}) | /prior {:.3f} | first fit {:.3f} | fits {} | other {:+.1f} ({})".format(
            name, rec["injected"], rec["injected_over_prior"], rec["recovered_minus_zero_over_injected"], rec["error_from_the_parts"],
            rec["prior_alone_plain"], rec["prior_alone_fits"], rec["ratio_over_prior_alone"], rec["first_fit_only"], [int(v) for v in rec["n_fits"]],
            rec["largest_other_shift_over_its_error"], rec["which_other"]), "= max {:.2f} post. err.".format(rec["largest_other_in_posterior_errors"]))
    write("P_sum", out)


def step_report():
    out = {"label": "sandbox, not a result", "parts": {}}
    for name in sorted(os.listdir(PARTS)):
        if name.endswith(".json"):
            out["parts"][name[:-5]] = T.load_json(os.path.join(PARTS, name))
    pay = os.path.join(ROOT, "task_book", "G3_payload")
    out["sha256"] = {"g3fit2.py": T.sha256_file(os.path.join(pay, "g3fit2.py")), "g3fit.py": T.sha256_file(os.path.join(pay, "g3fit.py")),
                     "run_sandbox2.py": T.sha256_file(os.path.abspath(__file__)), "fsh2.py": G.SHA_FSH2}
    print(T.write_json(os.path.join(HERE, "sandbox_report_2.json"), out), out["sha256"], list(out["parts"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--inj", default="zero")
    ap.add_argument("--n-pe", type=int, default=N_PE)
    ap.add_argument("--parts", default="0:10")
    ap.add_argument("--size", type=float, default=1.0)
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.parts.split(":"))
    steps = {"S": step_s, "M1": step_m1, "K": lambda: step_k(a.inj, a.n_pe, a.size), "K_sum": step_k_sum,
             "P": lambda: step_p(a.inj, range(lo, hi)), "P_sum": step_p_sum, "report": step_report}
    try:
        import sandbox2_extra as X  # noqa: E402  (items 6, 7, 8: traces, model noise, J/psi)
        steps.update(X.steps(a))
    except ImportError:
        pass
    steps[a.step]()
