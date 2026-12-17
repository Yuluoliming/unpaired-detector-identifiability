# -*- coding: utf-8 -*-
"""Sandbox checks of task_book\\G3_payload\\g3fit.py.  Every number written here is a sandbox number, not a result.

Run: python -B run_sandbox.py --step <A | X | B_record | B_fresh | CD | LIN | IT | J | report>
Each step writes parts\\<step>.json; "report" joins them into sandbox_report.json.
Seeds (none is used by a formal run of fsh2, fnd6b, fnd6c or idn_lib): model side 52211001 (fsh2's formal seed is
40267001), resampling of the Z pairs 52212001, J/psi pseudo-data 55213001, self-test 52210001 (default of g3fit).
"""
import argparse
import ctypes
import hashlib
import os
import sys
import time
from ctypes import wintypes

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
PARTS = os.path.join(HERE, "parts")
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
import g3fit as G  # noqa: E402
import taskkit as T  # noqa: E402

SEED_MODEL, SEED_BOOT, SEED_PSJ = 52211001, 52212001, 55213001
N_PE = 50
MAX_FITS = 5                     # fixed before any run: the largest number of fits of an iterated fit
P_S2 = {"Z": (os.path.join(ROOT, "studies", "FSH2", "S2_Z.json"), "2d39a159fb4c43c84098486b586deff0789b5930a503a6900cae652441a23884"),
        "J": (os.path.join(ROOT, "studies", "FSH2", "S2_J.json"), "1f9b7249fb14017e973f14f4a077e6e2887e71259b3fff4dcaf450c9bdc1922d")}
P_S3 = (os.path.join(ROOT, "studies", "FSH2", "S3_fisher.json"), "13e6c6e0051f55dd757503d3aba08d72454c7bddd57a306336faf001ccd10dc4")
TIMES = {}
KINDS = ("a", "kappa", "c", "s", "d")


class Timer(object):
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()

    def __exit__(self, *exc):
        TIMES.setdefault(self.name, []).append(round(time.time() - self.t0, 3))


def peak_mb():
    """Peak working set of this process in MB (Windows)."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in (
            "peak_ws", "ws", "qpp", "qp", "qpnp", "qnp", "pagefile", "peak_pagefile")]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return None
    return round(pmc.peak_ws / 2.0 ** 20, 1)


def write(step, out):
    os.makedirs(PARTS, exist_ok=True)
    out.update({"step": step, "label": "sandbox, not a result", "times_s": TIMES, "peak_memory_mb": peak_mb(),
                "seeds": {"model": SEED_MODEL, "resampling_Z": SEED_BOOT, "pseudo_J": SEED_PSJ}})
    T.write_json(os.path.join(PARTS, step + ".json"), out)
    print("written parts/{}.json  peak memory {} MB  times {}".format(step, out["peak_memory_mb"], TIMES))


def start(n_rep=None):
    with Timer("setup (load frozen fsh2)"):
        f = G.setup(SEED_MODEL, n_rep)
    with Timer("check_inputs (13 sha256)"):
        if not G.check_inputs():
            raise RuntimeError("an input of fsh2 does not have the recorded sha256")
    return f


def jac_disk(res, theta=None, budget=None):
    """Derivatives of one resonance at theta from parts\\jac_*.npz, computed and saved when absent."""
    t = G.theta_array(theta)
    key = ("jac", res, tuple(float(v) for v in t))
    path = os.path.join(PARTS, "jac_{}_{}_{}.npz".format(res, SEED_MODEL, hashlib.sha256(t.tobytes()).hexdigest()[:12]))
    if key in G.CACHE:
        return
    if os.path.exists(path):
        with np.load(path) as z:
            G.CACHE[key] = (z["jac"], z["dev"])
        return
    if budget is not None:
        if budget[0] <= 0:
            raise RuntimeError("BUDGET: run the step again to continue")
        budget[0] -= 1
    G.baseline(res)
    with Timer("jacobian {} (48 evaluations, {})".format(res, "theta = 0, fsh2.jacobian" if not np.any(t) else "theta != 0")):
        G.jacobian(t, res, G.bins_used(res, "data"))
    os.makedirs(PARTS, exist_ok=True)
    np.savez(path, jac=G.CACHE[key][0], dev=G.CACHE[key][1], theta=t)


def model_timed(res):
    with Timer("world + kernel draws {} (fsh2.world, fsh2.prepare)".format(res)):
        G.model(res)
    with Timer("baseline {} (one evaluation of the sums)".format(res)):
        G.baseline(res)


# ----------------------------------------------------------------------------- A, X
def step_a():
    with Timer("self_test"):
        st = G.self_test()
    for k, v in st.items():
        print(k, v)
    write("A", {"self_test": st})


def step_x():
    """The loop of g3fit.jac24 against fsh2.jacobian at zero (few draws), and the layer of the pseudo-data."""
    start({"Z": 2, "J": 20})
    out = {}
    for res in "ZJ":
        G.model(res)
        ref = G.jac24(res, np.zeros(12))
        own = G.jac24(res, np.full(12, 1.0e-300))          # takes the loop; 1e-300 changes no number
        fin = np.isfinite(ref[0]) & np.isfinite(own[0])
        out[res] = {"max_abs_diff_jac": float(np.max(np.abs(ref[0][fin] - own[0][fin]))),
                    "same_non_finite": bool(np.array_equal(np.isfinite(ref[0]), np.isfinite(own[0]))),
                    "max_abs_diff_dev": float(np.nanmax(np.abs(ref[1] - own[1]))), "max_abs_jac": float(np.max(np.abs(ref[0][fin])))}
        print(res, out[res])
    write("X", {"jac24_against_fsh2_jacobian": out})


# ----------------------------------------------------------------------------- B
def s3_reference():
    if T.sha256_file(P_S3[0]) != P_S3[1]:
        raise RuntimeError("S3_fisher.json changed")
    for r in T.load_json(P_S3[0])["scenarios"]:
        if r["sets"] == "ZJ" and r["binning"] == "split" and r["charge_statistic"] and r["sigma_q"] == 0.0:
            pr = np.array(r["prior"])
            return {"names": r["names"], "prior": pr, "2": np.array(r["post_err"]), "1": np.array(r["rho_par_c1"]) * pr,
                    "0": np.array(r["rho_par_raw"]) * pr}
    raise KeyError("scenario")


def forecast_block(with_model_noise):
    """Posterior errors at the data size from the cache (record or fresh draws) against S3_fisher.json."""
    ref, sig = s3_reference(), G.prior_sigma()
    used = G.bins_used("ZJ", "data")
    parts, js, cs = [], [], []
    for res in "ZJ":
        u = {res: used[res]}
        J, dev = G.jacobian(None, res, u, with_dev=True)
        with Timer("covariance {} (data size, forecast terms)".format(res)):
            C = G.covariance(res, "data", u, terms="forecast")
        parts.append(G.information(J, C, dev))
        js.append(J)
        cs.append(C)
    out = {"names": G.names(), "prior_equal": bool(np.array_equal(sig, ref["prior"]) and G.names() == ref["names"]),
           "bins_used": {r: int(m.sum()) for r, m in used.items()}, "n_stat": int(sum(j.shape[0] for j in js)), "fsh2": {}, "g3fit": {}, "ratio": {}}
    f = G.fsh()
    out["noise_share_of_information"] = {res: np.diag(N) / np.diag(F) for res, (F, N) in zip("ZJ", parts)}
    out["negative_eigenvalues_set_to_zero"] = {res: {c: int(f.non_negative(F - float(c) * N, sig)[1]) for c in ("2", "1", "0")}
                                               for res, (F, N) in zip("ZJ", parts)}
    print("noise share of the diagonal of F:", {k: np.round(v, 3) for k, v in out["noise_share_of_information"].items()})
    print("negative eigenvalues set to zero:", out["negative_eigenvalues_set_to_zero"])
    for c in ("2", "1", "0"):
        got = G.forecast(parts, sig, float(c))["post_err"]
        out["fsh2"][c], out["g3fit"][c], out["ratio"][c] = ref[c], got, got / ref[c]
        print("noise x{}: g3fit / fsh2 = {}".format(c, np.round(got / ref[c], 4)))
    import scipy.linalg as sla
    Jall, Call = np.vstack(js), sla.block_diag(*cs)
    S0 = G.statistics(None, "ZJ", used)[0]
    with Timer("fit (12 parameters, {} statistics)".format(Jall.shape[0])):
        plain = G.fit(S0, S0, Jall, Call, sig, model_dev=G.model_dev("ZJ", used) if with_model_noise else None)
    out["plain_fit_post_err"] = plain["post_err"]
    out["ratio_plain_fit_to_fsh2_noise_x0"] = plain["post_err"] / ref["0"]
    out["ratio_plain_fit_to_fsh2_quoted"] = plain["post_err"] / ref["2"]
    print("plain fit / fsh2 raw:", np.round(out["ratio_plain_fit_to_fsh2_noise_x0"], 6))
    print("plain fit / fsh2 quoted:", np.round(out["ratio_plain_fit_to_fsh2_quoted"], 4))
    if with_model_noise:
        out["plain_fit_total_err_with_noise_of_S0"] = plain["total_err"]
        out["ratio_total_to_post"] = plain["total_err"] / plain["post_err"]
        print("with the noise of S0 at the data size: total / posterior =", np.round(out["ratio_total_to_post"], 2))
    return out


def step_b_record():
    """From fsh2's own records: the algebra of g3fit must give fsh2's numbers."""
    with Timer("setup (load frozen fsh2)"):
        G.setup(SEED_MODEL)
    for res in "ZJ":
        with Timer("load_record {}".format(res)):
            G.load_record(res, *P_S2[res])
    out = forecast_block(False)
    out["source"] = "records S2_Z.json, S2_J.json of fsh2 (its seed 40267001; nothing drawn here)"
    out["max_rel_diff"] = {c: float(np.max(np.abs(out["ratio"][c] - 1.0))) for c in out["ratio"]}
    out["max_rel_diff_plain_fit_vs_noise_x0"] = float(np.max(np.abs(out["ratio_plain_fit_to_fsh2_noise_x0"] - 1.0)))
    print(out["max_rel_diff"], out["max_rel_diff_plain_fit_vs_noise_x0"], out["bins_used"])
    write("B_record", out)


def step_b_fresh():
    """Fresh draws with the sandbox seed: the whole chain of g3fit at fsh2's sizes (16 and 300 draws)."""
    start()
    for res in "ZJ":
        model_timed(res)
        jac_disk(res)
    out = forecast_block(True)
    out["source"] = "fresh kernel draws, seed {}".format(SEED_MODEL)
    out["worlds"] = {res: {"n_pairs": int(G.model(res)["w"]["n"]), "n_rep": G.model(res)["n_rep"],
                           "n_invalid": G.baseline(res)["n_invalid"]} for res in "ZJ"}
    wz = G.model("Z")["w"]
    out["worlds"]["Z"].update({"n_q_flip": int(wz["n_q_flip"]), "n_rpt_bad": int(wz["n_rpt_bad"])})
    write("B_fresh", out)


# ----------------------------------------------------------------------------- C, D
def z_frame(with_pre=True):
    """What every Z-only step needs: masks, S0, J, C at the size of world F, priors."""
    start()
    model_timed("Z")
    jac_disk("Z")
    used = G.bins_used("Z", "model")
    with Timer("statistics (theta = 0, cached baseline)"):
        S0 = G.statistics(None, "Z", used)[0]
    J, dev = G.jacobian(None, "Z", used, with_dev=True)
    with Timer("covariance Z (size of world F)"):
        C = G.covariance("Z", "model", used)
    return {"used": used, "S0": S0, "J": J, "dev": dev, "C": C, "sig": G.prior_sigma(), "D": G.model_dev("Z", used),
            "S0loo": G.flat({"Z": G.baseline("Z")["loo"]}, used)}


def iterate_fixed_j(fr, S_obs, cols):
    """Iterated fit that re-evaluates only S at every fit and keeps the derivatives of theta = 0."""
    def stat_fn(t):
        full = np.zeros(12)
        full[cols] = t
        with Timer("statistics (theta != 0, one evaluation)"):
            return G.statistics(full, "Z", fr["used"])[0]

    return G.fit_iterated(S_obs, fr["C"], fr["sig"][cols], stat_fn, lambda t: fr["J"][:, cols], MAX_FITS)


def jk_err(rows):
    """Jackknife error from the rows (groups, parameters) of leave-one-group-out estimates."""
    g = rows.shape[0]
    return np.sqrt((g - 1.0) / g * np.sum((rows - rows.mean(axis=0)) ** 2, axis=0))


def analyse(fr, pd, cols, t_star):
    """Fits of the pseudo-experiments of one injection with the parameters `cols` free."""
    used, S0, C = fr["used"], fr["S0"], fr["C"]
    Jc, sg, ts = fr["J"][:, cols], fr["sig"][cols], np.asarray(t_star)[cols]
    Sb, Sfull, Sloo = (G.flat({"Z": pd[k]}, used) for k in ("stats", "full", "loo"))
    with Timer("{} fits ({} parameters, {} statistics)".format(len(Sb), len(cols), S0.size)):
        fits = [G.fit(s, S0, Jc, C, sg) for s in Sb]
    full = G.fit(Sfull, S0, Jc, C, sg, model_dev=fr["D"])
    th, err = np.array([r["theta_hat"] for r in fits]), full["post_err"]
    pull = (th - ts) / err
    gm = full["post_cov"] @ np.linalg.solve(C, Jc).T                       # theta_hat = gm (S_obs - S0)
    jd, jm, jp = jk_err(Sloo @ gm.T), jk_err(fr["S0loo"] @ gm.T), jk_err((Sloo - fr["S0loo"]) @ gm.T)
    chi = np.array([r["chi2"] for r in fits])
    noise = G.information(Jc, C, fr["dev"][:, :, cols])[1]
    thn = np.array([G.fit(s, S0, Jc, C, sg, noise_info=noise)["theta_hat"] for s in Sb])
    it = iterate_fixed_j(fr, Sfull, cols)
    return {"names": [G.names()[i] for i in cols], "theta_star": ts, "post_err": err, "theta_hat": th,
            "noise_off_theta_hat": thn, "noise_off_mean": thn.mean(axis=0),
            "noise_off_pull_sd": ((thn - ts) / err).std(axis=0, ddof=1),
            "full_fixed_J_iterated": it["theta_hat"], "full_fixed_J_n_fits": it["n_fits"], "full_fixed_J_converged": it["converged"],
            "full_fixed_J_chi2": it["chi2"],
            "expected_linear": full["post_cov"] @ full["info"] @ ts,     # what the prior leaves of theta_star if S were linear
            "pull_sd_err": 1.0 / np.sqrt(2.0 * (len(fits) - 1)),
            "mean": th.mean(axis=0), "sd": th.std(axis=0, ddof=1), "pull_mean": pull.mean(axis=0),
            "pull_sd": pull.std(axis=0, ddof=1), "cover68": (np.abs(pull) < 1.0).mean(axis=0),
            "cover95": (np.abs(pull) < 1.96).mean(axis=0), "full_theta_hat": full["theta_hat"],
            "full_pull": (full["theta_hat"] - ts) / err, "jk_err_data": jd, "jk_err_model": jm, "jk_err_paired": jp,
            "corr_data_model": (jd ** 2 + jm ** 2 - jp ** 2) / (2.0 * jd * jm), "total_err": full["total_err"],
            "chi2_mean": float(chi.mean()), "chi2_sd": float(chi.std(ddof=1)), "chi2_full": full["chi2"],
            "n_stat": full["n_stat"], "k_eff": full["k_eff"], "p_full": full["p_value"],
            "p_full_fixed_truth": full["p_value_fixed_truth"],
            "p_median_replicas": float(np.median([r["p_value_fixed_truth"] for r in fits])),
            "n_dropped_max": int(max(r["n_dropped"] for r in fits))}


def covariance_check(fr, pd):
    """Spread of the resampled statistics against the diagonal of C, and pairs per bin against the model."""
    used = fr["used"]
    var = G.flat({"Z": pd["stats"]}, used).var(axis=0, ddof=1) / np.diag(fr["C"])
    exp = G.pairs_per_bin("Z", "model")[used["Z"]]
    got = pd["pairs_bin"][used["Z"]]
    return {"variance_ratio_mean": [float(var[i::3].mean()) for i in range(3)],
            "variance_ratio_median": [float(np.median(var[i::3])) for i in range(3)],
            "order": ["mean mass", "sd of the mass", "mean Q"], "bins": int(used["Z"].sum()),
            "pairs_fullsim_in_used_bins": float(got.sum()), "pairs_model_in_used_bins": float(exp.sum()),
            "pairs_ratio_min_median_max": [float(v) for v in np.percentile(got / exp, [0, 50, 100])],
            "pairs_per_bin_min": float(got.min()), "pairs_outside_used_bins": float(pd["pairs_bin"][~used["Z"]].sum())}


INJ = {"zero": {}, "a": {"a_g0": 1.0e-3, "a_g1": 1.0e-3}, "kappa": {"kappa_g0": 0.05, "kappa_g1": 0.05},
       "c": {"c_g0": 1.0e-3, "c_g1": 1.0e-3}, "s": {"s_g0": 1.0e-3, "s_g1": 1.0e-3}, "d": {"d_g0": 1.0e-3, "d_g1": 1.0e-3}}


def step_cd():
    fr = z_frame()
    sets = {"ten": G.columns(KINDS), "twelve": list(range(12))}
    out = {"n_pe": N_PE, "free": {k: [G.names()[i] for i in v] for k, v in sets.items()}, "prior": fr["sig"], "runs": {}}
    zero = {}
    for name, th in INJ.items():
        for bin_by in (("observed",) if name == "zero" else ("observed", "baseline")):
            with Timer("pseudo_data_Z ({} pseudo-experiments)".format(N_PE)):
                pd = G.pseudo_data_Z(th, N_PE, SEED_BOOT, bin_by)
            if name == "zero":
                out["covariance_check"] = covariance_check(fr, pd)
            for sname, cols in sets.items():
                rec = analyse(fr, pd, cols, G.theta_array(th))
                if name == "zero":
                    zero[sname] = rec
                z = zero[sname]
                diff = rec["theta_hat"] - z["theta_hat"]                 # same resampling: paired
                rec["minus_zero_mean"] = diff.mean(axis=0)
                rec["minus_zero_err"] = diff.std(axis=0, ddof=1) / np.sqrt(N_PE)
                rec["minus_zero_full"] = rec["full_theta_hat"] - z["full_theta_hat"]
                rec["minus_zero_noise_off"] = (rec["noise_off_theta_hat"] - z["noise_off_theta_hat"]).mean(axis=0)
                rec["minus_zero_full_fixed_J_iterated"] = rec["full_fixed_J_iterated"] - z["full_fixed_J_iterated"]
                out["runs"]["{}|{}|{}".format(name, bin_by, sname)] = rec
                inj = np.flatnonzero(rec["theta_star"])
                print("{:6s} {:8s} {:6s} pull mean {} sd {}".format(name, bin_by, sname, np.round(rec["pull_mean"], 2), np.round(rec["pull_sd"], 2)))
                if inj.size:
                    print("       recovered/injected raw {}  minus zero {} +- {}".format(
                        np.round(rec["mean"][inj] / rec["theta_star"][inj], 4), np.round(rec["minus_zero_mean"][inj] / rec["theta_star"][inj], 4),
                        np.round(rec["minus_zero_err"][inj] / rec["theta_star"][inj], 4)))
                    print("       prior alone {}  noise taken off once {}  full sample, fixed-J iterated {} ({} fits)".format(
                        np.round(rec["expected_linear"][inj] / rec["theta_star"][inj], 4),
                        np.round(rec["minus_zero_noise_off"][inj] / rec["theta_star"][inj], 4),
                        np.round(rec["minus_zero_full_fixed_J_iterated"][inj] / rec["theta_star"][inj], 4), rec["full_fixed_J_n_fits"]))
    for rec in out["runs"].values():
        del rec["theta_hat"], rec["noise_off_theta_hat"]
    # more pseudo-experiments of the zero injection, only to see whether a pull width away from 1 is a fluctuation
    with Timer("pseudo_data_Z (200 pseudo-experiments)"):
        pd = G.pseudo_data_Z({}, 200, SEED_BOOT)
    rec = analyse(fr, pd, sets["ten"], np.zeros(12))
    out["zero_200"] = {k: rec[k] for k in ("names", "pull_mean", "pull_sd", "pull_sd_err", "cover68", "cover95", "sd", "post_err", "chi2_mean")}
    print("zero, 200 pseudo-experiments: pull sd", np.round(rec["pull_sd"], 2), "+-", round(rec["pull_sd_err"], 3), "mean", np.round(rec["pull_mean"], 2))
    write("CD", out)


# ----------------------------------------------------------------------------- linearity, iterated fits
def step_lin():
    """Model against model without noise: one linear fit of the statistics at theta_star."""
    fr = z_frame()
    cols = G.columns(KINDS)
    Jc, sg = fr["J"][:, cols], fr["sig"][cols]
    err = G.fit(fr["S0"], fr["S0"], Jc, fr["C"], sg)["post_err"]
    noise = G.information(Jc, fr["C"], fr["dev"][:, :, cols])[1]
    nm, rows = [G.names()[i] for i in cols], []
    for kind in KINDS:
        idx = [i for i, n in enumerate(nm) if n.startswith(kind + "_")]
        for label, size in (("3 posterior errors", 3.0 * err[idx]), ("10 posterior errors", 10.0 * err[idx]),
                            ("1 prior width", sg[idx]), ("5 prior widths", 5.0 * sg[idx])):
            t = np.zeros(12)
            t[[cols[i] for i in idx]] = size
            S = G.statistics(t, "Z", fr["used"])[0]
            r = G.fit(S, fr["S0"], Jc, fr["C"], sg)
            oth = [i for i in range(len(cols)) if i not in idx]
            rn = G.fit(S, fr["S0"], Jc, fr["C"], sg, noise_info=noise)
            ri = iterate_fixed_j(fr, S, cols)
            t10 = np.zeros(len(cols))
            t10[idx] = size
            rows.append({"kind": kind, "size": label, "injected": size, "recovered_over_injected": r["theta_hat"][idx] / size,
                         "expected_linear_over_injected": (r["post_cov"] @ r["info"] @ t10)[idx] / size,
                         "noise_taken_off_once": rn["theta_hat"][idx] / size,
                         "fixed_J_iterated": ri["theta_hat"][idx] / size, "fixed_J_n_fits": ri["n_fits"],
                         "fixed_J_converged": ri["converged"],
                         "fixed_J_miss_in_errors": (ri["theta_hat"][idx] - size) / err[idx],
                         "fixed_J_others_in_errors": float(np.max(np.abs(ri["theta_hat"][oth] / err[oth]))),
                         "miss_in_posterior_errors": (r["theta_hat"][idx] - size) / err[idx],
                         "largest_shift_of_others_in_errors": float(np.max(np.abs(r["theta_hat"][oth] / err[oth]))),
                         "chi2_of_linearisation": r["chi2"], "n_not_finite": r["n_dropped"]})
            print(kind, label, np.round(size, 6), "rec/inj", np.round(rows[-1]["recovered_over_injected"], 4), "miss/err",
                  np.round(rows[-1]["miss_in_posterior_errors"], 2), "others", round(rows[-1]["largest_shift_of_others_in_errors"], 2),
                  "chi2", round(r["chi2"], 1), "| prior alone", np.round(rows[-1]["expected_linear_over_injected"], 4),
                  "| noise off", np.round(rows[-1]["noise_taken_off_once"], 4), "| fixed-J iterated", np.round(rows[-1]["fixed_J_iterated"], 4),
                  "fits", ri["n_fits"], "conv", ri["converged"], "others", round(rows[-1]["fixed_J_others_in_errors"], 2))
    write("LIN", {"names": nm, "post_err_world_size": err, "prior": sg, "rows": rows, "n_stat": int(fr["S0"].size),
                  "noise_share_of_information": np.diag(noise) / np.diag(G.information(Jc, fr["C"])[0])})


def step_it(case, budget):
    """Iterated fits (at most MAX_FITS fits).  Derivatives away from zero are kept in parts\\jac_*.npz."""
    fr = z_frame()
    cols = G.columns(KINDS)
    sg, used = fr["sig"][cols], fr["used"]

    def full12(t10):
        t = np.zeros(12)
        t[cols] = t10
        return t

    def stat_fn(t10):
        with Timer("statistics (one evaluation)"):
            return G.statistics(full12(t10), "Z", used)[0]

    def jac_fn(t10):
        jac_disk("Z", full12(t10), budget)
        return G.jacobian(full12(t10), "Z", used)[:, cols]

    star = {"a_5_prior": {"a_g0": 1.0e-2, "a_g1": 1.0e-2}, "kappa_5_prior": {"kappa_g0": 0.75, "kappa_g1": 0.75},
            "kappa_0.05_fullsim": {"kappa_g0": 0.05, "kappa_g1": 0.05}, "zero_fullsim": {}}[case]
    if case.endswith("fullsim"):
        S_obs = G.flat({"Z": G.pseudo_data_Z(star, 1, SEED_BOOT)["full"]}, used)
        kind = "full simulation of world F, the sample as it is, injected"
    else:
        S_obs = G.statistics(star, "Z", used)[0]
        kind = "model at theta_star, same random numbers, no noise"
    res = G.fit_iterated(S_obs, fr["C"], sg, stat_fn, jac_fn, MAX_FITS)
    ts = G.theta_array(star)[cols]
    for p in res["path"]:
        print("fit", p["fit"], "max move", round(p["max_move_in_errors"], 3), "theta", np.round(p["theta_hat"], 6))
    write("IT_" + case, {"case": case, "pseudo_data": kind, "names": [G.names()[i] for i in cols], "theta_star": ts,
                         "max_fits": MAX_FITS, "converged": res["converged"], "n_fits": res["n_fits"], "path": res["path"],
                         "theta_hat": res["theta_hat"], "post_err": res["post_err"], "chi2": res["chi2"],
                         "miss_in_errors": (res["theta_hat"] - ts) / res["post_err"]})


# ----------------------------------------------------------------------------- J/psi: kernel against kernel
def step_j(n_pe, n_draw, resample):
    """Z from the full simulation plus J/psi from kernel draws; twelve parameters; zero and eps = 3 MeV."""
    import scipy.linalg as sla
    start()
    for res in "ZJ":
        model_timed(res)
        jac_disk(res)
    out = {"n_pe": n_pe, "n_draw": n_draw, "pairs_resampled": bool(resample), "runs": {}}
    sig = G.prior_sigma()
    for name, th in (("zero", {}), ("eps", {"eps_g0": 3.0e-3, "eps_g1": 3.0e-3})):
        with Timer("pseudo_data_J ({} pseudo-experiments x {} draws)".format(n_pe, n_draw)):
            pj = G.pseudo_data_J(th, n_pe, SEED_PSJ, n_draw, bool(resample))
        pz = G.pseudo_data_Z(th, n_pe, SEED_BOOT)
        if name == "zero":
            nj = pj["pairs_bin"]
            used = {"Z": G.bins_used("Z", "model")["Z"], "J": G.bins_used("J", {"J": nj})["J"]}
            S0 = G.statistics(None, "ZJ", used)[0]
            J, dev = G.jacobian(None, "ZJ", used, with_dev=True)
            C = sla.block_diag(G.covariance("Z", "model", {"Z": used["Z"]}), G.covariance("J", {"J": nj}, {"J": used["J"]}))
            nz = 3 * int(used["Z"].sum())
            F, N = G.information(J, C, dev)
            out["noise_share_of_information"] = np.diag(N) / np.diag(F)
            print("noise share of the diagonal of J^T C^-1 J:", np.round(out["noise_share_of_information"], 3))
            var = G.flat({"J": pj["stats"]}, {"J": used["J"]}).var(axis=0, ddof=1) / np.diag(C)[nz:]
            out["J_bins_used"], out["J_effective_pairs_used"] = int(used["J"].sum()), float(nj[used["J"]].sum())
            out["J_variance_ratio_mean"] = [float(var[i::3].mean()) for i in range(3)]
        Sb = np.hstack([G.flat({"Z": pz["stats"]}, {"Z": used["Z"]}), G.flat({"J": pj["stats"]}, {"J": used["J"]})])
        fits = [G.fit(s, S0, J, C, sig) for s in Sb]
        t = np.array([r["theta_hat"] for r in fits])
        err, ts = fits[0]["post_err"], G.theta_array(th)
        out["runs"][name] = {"names": G.names(), "theta_star": ts, "post_err": err, "mean": t.mean(axis=0), "sd": t.std(axis=0, ddof=1),
                             "pull_mean": ((t - ts) / err).mean(axis=0), "pull_sd": ((t - ts) / err).std(axis=0, ddof=1),
                             "chi2_mean": float(np.mean([r["chi2"] for r in fits])), "n_stat": fits[0]["n_stat"]}
        with Timer("iterated fit, 12 parameters, Z and J/psi, derivatives kept"):
            it = G.fit_iterated(Sb.mean(axis=0), C, sig, lambda t: G.statistics(t, "ZJ", used)[0], lambda t: J, MAX_FITS)
        out["runs"][name].update({"expected_linear": fits[0]["post_cov"] @ fits[0]["info"] @ ts,
                                  "mean_statistics_fixed_J_iterated": it["theta_hat"], "fixed_J_n_fits": it["n_fits"],
                                  "fixed_J_converged": it["converged"]})
        print(name, "mean", np.round(t.mean(axis=0), 6))
        print(name, "fixed-J iterated on the mean statistics", np.round(it["theta_hat"], 6), it["n_fits"], it["converged"])
        print(name, "post_err", np.round(err, 6))
        print(name, "pull mean", np.round(out["runs"][name]["pull_mean"], 2), "sd", np.round(out["runs"][name]["pull_sd"], 2))
    write("J" if resample else "J_same_pairs", out)


def step_report():
    out ={"label": "sandbox, not a result", "parts": {}}
    for name in sorted(os.listdir(PARTS)):
        if name.endswith(".json"):
            out["parts"][name[:-5]] = T.load_json(os.path.join(PARTS, name))
    out["sha256"] = {"g3fit.py": T.sha256_file(os.path.join(ROOT, "task_book", "G3_payload", "g3fit.py")),
                     "run_sandbox.py": T.sha256_file(os.path.abspath(__file__)), "fsh2.py": G.SHA_FSH2}
    print(T.write_json(os.path.join(HERE, "sandbox_report.json"), out), list(out["parts"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--case", default="a_5_prior")
    ap.add_argument("--budget", type=int, default=2)
    ap.add_argument("--n-pe", type=int, default=20)
    ap.add_argument("--n-draw", type=int, default=300)
    ap.add_argument("--resample", type=int, default=1)
    a = ap.parse_args()
    {"A": step_a, "X": step_x, "B_record": step_b_record, "B_fresh": step_b_fresh, "CD": step_cd, "LIN": step_lin,
     "IT": lambda: step_it(a.case, [a.budget]), "J": lambda: step_j(a.n_pe, a.n_draw, a.resample), "report": step_report}[a.step]()
