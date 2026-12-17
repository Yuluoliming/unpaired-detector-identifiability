# -*- coding: utf-8 -*-
"""Joins the parts of the third sandbox into sandbox_report_3.json and prints the tables of the report.
Reads only parts3\\.  Sandbox numbers, not results."""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "task_book", "G3_payload"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import g3fit3 as G3   # noqa: E402

PARTS = os.path.join(HERE, "parts3")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]


def jload(name):
    p = os.path.join(PARTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def load_run(run):
    """All pseudo-experiments of a run, joined over its files."""
    files = sorted(glob.glob(os.path.join(PARTS, "pe_%s_[0-9][0-9][0-9]_[0-9][0-9][0-9].npz" % run)))
    if not files:
        return None
    parts = [dict(np.load(p, allow_pickle=False)) for p in files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("b", "theta_hat", "chi2", "chi2_exact", "n_fits", "converged", "recomputed",
                                                               "n_dropped", "last_move", "err", "seconds", "data_s", "model_s", "fit_s", "evals")}
    if np.unique(out["b"]).size != out["b"].size:
        raise RuntimeError("a pseudo-experiment appears twice in " + run)
    for k in ("m", "theta_star", "err0", "prior"):
        out[k] = parts[0][k]
        if any(not np.allclose(p[k], parts[0][k], rtol=1e-12, atol=0) for p in parts):
            raise RuntimeError("%s differs between the files of %s" % (k, run))
    out["m_info"] = json.loads(str(parts[0]["m_info"]))
    out["peak_gb"] = float(max(p["peak_gb"] for p in parts))
    out["pull"] = (out["theta_hat"] - out["m"]) / out["err"]
    return out


def summary(r, vtot=None):
    n, pull = r["b"].size, r["pull"]
    s = {"n": int(n), "mean_pull": pull.mean(axis=0), "sd_pull": pull.std(axis=0, ddof=1),
         "in1": (np.abs(pull) <= 1.0).sum(axis=0), "in196": (np.abs(pull) <= 1.96).sum(axis=0),
         "prior_shift": (r["m"] - r["theta_star"]) / r["err0"], "chi2_mean": float(r["chi2"].mean()), "chi2_sd": float(r["chi2"].std(ddof=1)),
         "n_fits_counts": {int(k): int((r["n_fits"] == k).sum()) for k in np.unique(r["n_fits"])},
         "not_converged": int((~r["converged"]).sum()), "recomputed": int(r["recomputed"].sum()), "dropped_statistics": int(r["n_dropped"].sum()),
         "seconds_per_pe": float(np.median(r["seconds"])), "theta_star": r["theta_star"], "m": r["m"],
         "mean_theta_hat": r["theta_hat"].mean(axis=0), "lines": G3.lines(n), "peak_gb": r["peak_gb"],
         "seconds_split_median": [float(np.median(r[k])) for k in ("data_s", "model_s", "fit_s")], "m_info": r["m_info"]}
    if vtot is not None:
        d = np.sqrt(np.diag(vtot))
        R = vtot / np.outer(d, d)
        s["N_pbar_Rinv_pbar"] = float(n * s["mean_pull"] @ np.linalg.solve(R, s["mean_pull"]))
    return s


def judge(pull_i, sign):
    """The four lines of criterion 1 for the pulls of the injected parameter."""
    n = pull_i.size
    L = G3.lines(n)
    mean, signed = float(pull_i.mean()), float((sign * pull_i).mean())
    in1, in196 = int((np.abs(pull_i) <= 1.0).sum()), int((np.abs(pull_i) <= 1.96).sum())
    return {"n": int(n), "mean": mean, "signed_mean": signed, "sd": float(pull_i.std(ddof=1)), "in1": in1, "in196": in196, "lines": L,
            "pass": bool(abs(mean) <= L["mean"] and abs(signed) <= L["mean"] and L["in1"][0] <= in1 <= L["in1"][1] and in196 >= L["in196"])}


def fmt(v, spec="%+.2f"):
    return " | ".join(spec % x for x in np.atleast_1d(v))


def main():
    out = {"note": "sandbox numbers, not results"}
    for name in ("selftest", "pool_info", "xcheck", "timing", "assemble", "fs", "oof", "runs"):
        out[name] = jload(name + ".json")
    cfg = {}
    for c in ("K", "Z", "S", "F"):
        p = os.path.join(PARTS, "config_%s.npz" % c)
        if os.path.exists(p):
            with np.load(p) as z:
                cfg[c] = {k: z[k] for k in ("V_tot", "V_stat", "V_m", "prior", "delivered", "rho")}
    out["runs_summary"], out["criterion1"] = {}, {}
    runs = {}
    for run in ("K_zero", "S_zero", "Z_eps_g0_prior", "K_oof_a", "K_oof_d", "K_kappa5", "T_zero") + tuple(
            "%s_%s_%s" % (c, p, t) for c, p in (("K", "a_g0"), ("K", "kappa_g0"), ("K", "c_g1"), ("K", "d_g0"), ("K", "eps_g0"),
                                               ("K", "eps_g1"), ("S", "kappa_g0")) for t in "pm"):
        r = load_run(run)
        if r is None:
            continue
        runs[run] = r
        c = run[0] if run[0] in "KSZ" else "K"
        out["runs_summary"][run] = summary(r, cfg[c]["V_tot"] if c in cfg else None)
    # criterion 1 per injected parameter: each sign alone, and + and - together
    for c, par in (("K", "a_g0"), ("K", "kappa_g0"), ("K", "c_g1"), ("K", "d_g0"), ("K", "eps_g0"), ("K", "eps_g1"), ("S", "kappa_g0")):
        i, got = NAMES.index(par), {}
        both_p, both_s = [], []
        for t, sign in (("p", 1.0), ("m", -1.0)):
            run = "%s_%s_%s" % (c, par, t)
            if run in runs:
                got[t] = judge(runs[run]["pull"][:, i], sign)
                both_p.append(runs[run]["pull"][:, i])
                both_s.append(np.full(runs[run]["b"].size, sign))
        if len(both_p) == 2:
            pp, ss = np.concatenate(both_p), np.concatenate(both_s)
            j = judge(pp, 1.0)
            j["signed_mean"] = float((ss * pp).mean())
            j["pass"] = bool(j["pass"] and abs(j["signed_mean"]) <= j["lines"]["mean"])
            got["both"] = j
        if got:
            out["criterion1"]["%s_%s" % (c, par)] = got
    # the undeterminable case: all twelve parameters, lines of 50
    if "Z_eps_g0_prior" in runs:
        r = runs["Z_eps_g0_prior"]
        out["criterion2"] = {n: judge(r["pull"][:, i], 1.0) for i, n in enumerate(NAMES)}
        out["criterion2_eps_g0_mean_over_prior"] = float(r["theta_hat"][:, 5].mean() / r["prior"][5])
    # reference chi2 and p-values of the out-of-family runs
    ref = [runs[k]["chi2"] for k in runs if k.startswith("K_") and "oof" not in k and "kappa5" not in k]
    if ref:
        allc = np.concatenate(ref)
        out["reference_chi2"] = {"n": int(allc.size), "mean": float(allc.mean()), "sd": float(allc.std(ddof=1))}
        if "K_zero" in runs and len(ref) > 1:
            rest = np.concatenate([runs[k]["chi2"] for k in runs if k.startswith("K_") and "oof" not in k and "kappa5" not in k and k != "K_zero"])
            out["reference_chi2"]["ks_p_zero_against_rest"] = float(sps.ks_2samp(runs["K_zero"]["chi2"], rest).pvalue)
        out["oof_runs"] = {}
        for k in ("K_oof_a", "K_oof_d"):
            if k in runs:
                r = runs[k]
                p = np.array([(1.0 + np.sum(allc >= x)) / (allc.size + 1.0) for x in r["chi2"]])
                shift = (r["theta_hat"] / r["err"]).mean(axis=0)
                out["oof_runs"][k] = {"n": int(r["b"].size), "mean_shift": shift, "median_p": float(np.median(p)), "chi2_mean": float(r["chi2"].mean()),
                                      "largest_shift": float(np.max(np.abs(shift))), "fail": bool(np.max(np.abs(shift)) > 2.0 and np.median(p) >= 0.05),
                                      "shift_error": (r["theta_hat"] / r["err"]).std(axis=0, ddof=1) / np.sqrt(r["b"].size)}
    if "T_zero" in runs:
        r = runs["T_zero"]
        out["chi2_linearised_minus_exact"] = (r["chi2"] - r["chi2_exact"]).tolist()

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    with open(os.path.join(HERE, "sandbox_report_3.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=conv)
    # ---- tables
    print("PARAMETERS | " + " | ".join(NAMES))
    if out["assemble"]:
        for c, v in out["assemble"]["configs"].items():
            print("\nCONFIG", c, "statistics", v["n_stat"], "bins", v["bins"], "fewest", v["fewest_expected_pairs"])
            for k in ("sqrt_V_stat", "sqrt_V_m", "sqrt_V_tot", "delivered", "plain_posterior", "err_with_A", "err_with_F_minus_T"):
                if v[k] is not None:
                    print("%-22s | " % k + fmt(v[k], "%.3g"))
            for k in ("ratio_tot_over_stat", "rho", "T_diag_share", "T_draws_over_pairs_diag", "one_minus_cross_over_F_diag"):
                print("%-22s | " % k + fmt(v[k], "%.3f"))
            print("largest eigenvalue F^-1 T pairs %.3f draws %.3f; trace ratio draws/pairs %.3f; corr(a, eps) %s" % (
                v["largest_eigenvalue_F_inv_T"], v["largest_eigenvalue_F_inv_T_draws"], v["T_draws_over_pairs_trace_in_F_metric"], v["corr_a_eps"]))
        for r in "ZJ":
            sh = np.array(out["assemble"]["share_generator"][r])
            print("share of the generator pair, %s: per cell (m, (m-mean)^2, Q)" % r, np.round(sh, 3).tolist(), "mean", np.round(sh.mean(axis=0), 3).tolist())
    for run, s in out["runs_summary"].items():
        print("\nRUN", run, "n", s["n"], "chi2 %.1f +- %.1f" % (s["chi2_mean"], s["chi2_sd"]), "fits", s["n_fits_counts"], "not converged", s["not_converged"],
              "recomputed", s["recomputed"], "dropped", s["dropped_statistics"], "s/PE %.1f" % s["seconds_per_pe"], "split", np.round(s["seconds_split_median"], 1).tolist(),
              "peak GB %.2f" % s["peak_gb"], "N pRp %.1f" % s.get("N_pbar_Rinv_pbar", float("nan")))
        print("theta*/err0  | " + fmt(np.array(s["theta_star"]) / np.array(runs[run]["err0"])))
        print("prior shift  | " + fmt(s["prior_shift"]))
        print("mean pull    | " + fmt(s["mean_pull"]))
        print("sd pull      | " + fmt(s["sd_pull"], "%.2f"))
        print("within 1     | " + fmt(s["in1"], "%d"))
        print("within 1.96  | " + fmt(s["in196"], "%d"))
    print("\nCRITERION 1")
    for k, v in out["criterion1"].items():
        for t, j in v.items():
            print(k, t, "n %d mean %+.2f signed %+.2f sd %.2f in1 %d in196 %d lines %s pass %s" % (
                j["n"], j["mean"], j["signed_mean"], j["sd"], j["in1"], j["in196"], j["lines"], j["pass"]))
    if "criterion2" in out:
        print("\nCRITERION 2 eps_g0 mean over prior %.4f" % out["criterion2_eps_g0_mean_over_prior"])
        for k, j in out["criterion2"].items():
            print(k, "mean %+.2f sd %.2f in1 %d in196 %d pass %s" % (j["mean"], j["sd"], j["in1"], j["in196"], j["pass"]))
    print("\nREFERENCE chi2", out.get("reference_chi2"))
    for k, v in out.get("oof_runs", {}).items():
        print(k, "median p %.3f chi2 %.1f largest shift %.2f fail %s" % (v["median_p"], v["chi2_mean"], v["largest_shift"], v["fail"]))
        print("  mean shift | " + fmt(v["mean_shift"]))
    if out["fs"]:
        f = out["fs"]
        print("\nFULL SIMULATION n_part", f["n_part"], "statistics", f["n_stat"])
        print("sqrt V_tot | " + fmt(f["sqrt_V_tot"], "%.3g"))
        print("rho        | " + fmt(f["rho"], "%.3f"))
        print("zero mean  | " + fmt(f["zero_mean"], "%+.3g"))
        print("zero/err   | " + fmt(np.array(f["zero_mean"]) / np.array(f["zero_err"])))
        print("zero chi2", np.round(f["zero_chi2"], 0).tolist())
        for k, v in f["injections"].items():
            if k != "zero":
                print("%-9s theta* %.3g D %.4g e %.2g m %.4g |D-m| %.2g tol %.2g judged %s pass %s D/theta %.3f m/theta %.3f fits %s notconv %d" % (
                    k, max(v["theta_star"]), v["D"], v["e"], v["m_i"], abs(v["D"] - v["m_i"]), v["tolerance"], v["judged"], v["pass"],
                    v["D_over_theta"], v["m_over_theta"], sorted(set(v["n_fits"])), v["not_converged"]))
    if out["oof"]:
        o = out["oof"]
        print("\nOOF", {k: v for k, v in o.items() if k != "forms"})
        for k, v in o["forms"].items():
            print(k, "amp", v["amp"], "chi2 increment %.2f" % v["chi2_increment"], "solved", v.get("solved"), "\n  shift | " + fmt(v["shift"]))
    if "chi2_linearised_minus_exact" in out:
        print("\nchi2 linearised - exact:", np.round(out["chi2_linearised_minus_exact"], 4).tolist())
    # ---- rows for the report (markdown)
    print("\nMARKDOWN: injected parameter, per run")
    for run, r in runs.items():
        if run.endswith("_p") or run.endswith("_m") or run == "Z_eps_g0_prior":
            par = run[2:-2] if run != "Z_eps_g0_prior" else "eps_g0"
            i = NAMES.index(par)
            sign = float(np.sign(r["theta_star"][i]))
            j = judge(r["pull"][:, i], sign)
            others = np.delete(r["pull"].mean(axis=0), i)
            print("| %s | %s %s | %+.3g (%+.2f errors, %+.2f prior widths) | %+.2f | %+.2f | %+.2f | %.2f | %d | %d | %.0f | %s | %d | %+.2f to %+.2f |" % (
                run[0], par, "+" if sign > 0 else "-", r["theta_star"][i], r["theta_star"][i] / r["err0"][i], r["theta_star"][i] / r["prior"][i],
                (r["m"][i] - r["theta_star"][i]) / r["err0"][i], j["mean"], j["signed_mean"], j["sd"], j["in1"], j["in196"], r["chi2"].mean(),
                "/".join("%d" % (r["n_fits"] == k).sum() for k in (2, 3, 4, 5)), int((~r["converged"]).sum()), others.min(), others.max()))
    print("\nMARKDOWN: both signs together")
    for k, v in out["criterion1"].items():
        if "both" in v:
            j = v["both"]
            print("| %s | %s | %d | %+.2f | %+.2f | %.2f | %d | %d | %.2f; %d to %d; %d | %s |" % (
                k[0], k[2:], j["n"], j["mean"], j["signed_mean"], j["sd"], j["in1"], j["in196"], j["lines"]["mean"], j["lines"]["in1"][0],
                j["lines"]["in1"][1], j["lines"]["in196"], "pass" if j["pass"] else "FAIL"))
        for t in "pm":
            if t in v:
                j = v[t]
                print("    %s %s alone: pass %s (lines %.2f; %d to %d; %d)" % (k, t, j["pass"], j["lines"]["mean"], j["lines"]["in1"][0], j["lines"]["in1"][1], j["lines"]["in196"]))
    print("\nm needed fits:", {run: r["m_info"].get("n_fits") for run, r in runs.items() if r["m_info"]})
    print("seconds per PE (median):", {run: round(float(np.median(r["seconds"])), 1) for run, r in runs.items()})
    print("peak GB:", {run: round(r["peak_gb"], 2) for run, r in runs.items()})
    allpull = {run: (float(np.abs(r["pull"].mean(axis=0)).max()), float(r["pull"].std(axis=0, ddof=1).min()), float(r["pull"].std(axis=0, ddof=1).max())) for run, r in runs.items()}
    print("largest |mean pull|, sd range over the 12 parameters:", {k: tuple(round(x, 2) for x in v) for k, v in allpull.items()})


if __name__ == "__main__":
    main()
