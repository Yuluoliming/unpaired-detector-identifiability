# -*- coding: utf-8 -*-
"""Print selected fields of the parts written by run_sandbox.py (reading aid only)."""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
np.set_printoptions(linewidth=220, precision=3, suppress=False)


def load(name):
    with open(os.path.join(HERE, "parts", name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def arr(x):
    return np.array(x, dtype=float)


def show_cd(keys):
    d = load("CD")
    print("covariance_check", json.dumps(d["covariance_check"], indent=0))
    for key in keys:
        r = d["runs"][key]
        print("=====", key, "n_stat", r["n_stat"], "k_eff %.2f" % r["k_eff"])
        print("names        ", r["names"])
        for f in ("theta_star", "post_err", "total_err", "mean", "sd", "full_theta_hat", "jk_err_data", "jk_err_model", "jk_err_paired"):
            print("%-14s" % f, " ".join("%10.3e" % v for v in arr(r[f])))
        for f in ("pull_mean", "pull_sd", "full_pull", "cover68", "cover95", "corr_data_model"):
            print("%-14s" % f, " ".join("%10.2f" % v for v in arr(r[f])))
        print("%-14s" % "full/jk_paired", " ".join("%10.2f" % v for v in (arr(r["full_theta_hat"]) - arr(r["theta_star"])) / arr(r["jk_err_paired"])))
        print("%-14s" % "jkpair/post", " ".join("%10.2f" % v for v in arr(r["jk_err_paired"]) / arr(r["post_err"])))
        if "expected_linear" in r:
            print("%-14s" % "expected_lin", " ".join("%10.3e" % v for v in arr(r["expected_linear"])))
        print("%-14s" % "minus_zero", " ".join("%10.3e" % v for v in arr(r["minus_zero_mean"])))
        print("%-14s" % "minus_zero/err", " ".join("%10.2f" % v for v in arr(r["minus_zero_mean"]) / arr(r["post_err"])))
        print("chi2 mean %.1f sd %.1f | full sample chi2 %.1f p %.3g p_fixed %.3g | median p of replicas %.3g | dropped %d" % (
            r["chi2_mean"], r["chi2_sd"], r["chi2_full"], r["p_full"], r["p_full_fixed_truth"], r["p_median_replicas"], r["n_dropped_max"]))


def table_d(free="ten"):
    d = load("CD")
    print("injection | group | bins | raw | minus zero +- | prior alone | noise off | full fixed-J iterated | others: largest shift in errors (which)")
    for name in ("a", "kappa", "c", "s", "d"):
        for bin_by in ("observed", "baseline"):
            r = d["runs"]["{}|{}|{}".format(name, bin_by, free)]
            ts, err = arr(r["theta_star"]), arr(r["post_err"])
            inj = np.flatnonzero(ts)
            oth = [i for i in range(ts.size) if i not in inj]
            sh = arr(r["minus_zero_mean"])[oth] / err[oth]
            k = int(np.argmax(np.abs(sh)))
            for i in inj:
                print("%-6s %-9s %-8s raw %.4f | %.4f +- %.4f | %.4f | %.4f | %.4f (%d fits) | %+.2f (%s)" % (
                    name, r["names"][i], bin_by, arr(r["mean"])[i] / ts[i], arr(r["minus_zero_mean"])[i] / ts[i],
                    arr(r["minus_zero_err"])[i] / ts[i], arr(r["expected_linear"])[i] / ts[i],
                    arr(r["minus_zero_noise_off"])[i] / ts[i], arr(r["minus_zero_full_fixed_J_iterated"])[i] / ts[i],
                    r["full_fixed_J_n_fits"], sh[k], r["names"][oth[k]]))
    z = d["zero_200"]
    print("zero_200 pull sd", np.round(arr(z["pull_sd"]), 2), "+-", round(z["pull_sd_err"], 3))
    print("zero_200 pull mean", np.round(arr(z["pull_mean"]), 2))
    print("zero_200 cover68", np.round(arr(z["cover68"]), 2), "cover95", np.round(arr(z["cover95"]), 2))


def show_it():
    for name in sorted(os.listdir(os.path.join(HERE, "parts"))):
        if name.startswith("IT_") and name.endswith(".json"):
            r = load(name[:-5])
            print("=====", r["case"], "|", r["pseudo_data"], "| converged", r["converged"], "fits", r["n_fits"], "of", r["max_fits"])
            print("names     ", r["names"])
            print("theta_star", " ".join("%10.3e" % v for v in arr(r["theta_star"])))
            for p in r["path"]:
                print("fit %d      " % p["fit"], " ".join("%10.3e" % v for v in arr(p["theta_hat"])), "| max move %.3f chi2 %.1f" % (p["max_move_in_errors"], p["chi2"]))
            print("post_err  ", " ".join("%10.3e" % v for v in arr(r["post_err"])))
            print("miss/err  ", " ".join("%10.2f" % v for v in arr(r["miss_in_errors"])))
            print("times", {k: (len(v), round(float(np.mean(v)), 1)) for k, v in r["times_s"].items()}, "peak MB", r["peak_memory_mb"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["D"]:
        table_d(*sys.argv[2:3])
    elif sys.argv[1:2] == ["IT"]:
        show_it()
    else:
        show_cd(sys.argv[1:] or ["zero|observed|ten"])
