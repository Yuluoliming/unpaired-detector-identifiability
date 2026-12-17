# -*- coding: utf-8 -*-
"""Entry-by-entry comparison of the second implementation's answers with the first implementation's
(the planner's check; numbers from here are "my check").

usage: compare_answers.py <folder with reference.npz> [<answers file, default second\\answers.npz>]
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def main(ref_dir, ans_path):
    a, b = np.load(os.path.join(ref_dir, "reference.npz"), allow_pickle=True), np.load(ans_path, allow_pickle=True)
    err = np.sqrt(np.diag(a["V_tot"]))
    out = {"answers": ans_path, "rows": {}}
    print("%-24s %-14s %-12s %s" % ("quantity", "shape", "agreement", "measure"))
    for k in ("used_Z", "used_J"):
        same = bool(np.array_equal(a[k], b[k]))
        out["rows"][k] = {"identical": same, "n_used": int(a[k].sum()), "n_used_second": int(b[k].sum())}
        print("%-24s %-14s %-12s used %d against %d" % (k, a[k].shape, "identical" if same else "DIFFERENT", a[k].sum(), b[k].sum()))
    if not (out["rows"]["used_Z"]["identical"] and out["rows"]["used_J"]["identical"]):
        json.dump(out, open(os.path.join(HERE, "compare_answers.json"), "w"), indent=1)
        return
    sig = np.sqrt(np.diag(a["C"]))                                   # statistical error of each statistic at the fitted size
    for k in ("S_obs", "S_ref1_at_zero", "S_model_at_theta_star", "S_vm"):
        d = float(np.max(np.abs(a[k] - b[k]) / sig))
        out["rows"][k] = {"max_abs_diff_in_statistical_errors": d}
        print("%-24s %-14s %-12.2e largest difference in units of the statistic's error" % (k, a[k].shape, d))
    for k in ("J", "J2"):
        d = np.abs(a[k] - b[k])
        scale = np.maximum(np.abs(a[k]).max(axis=0, keepdims=True), 1e-300)
        out["rows"][k] = {"max_abs_diff_over_largest_of_column": float((d / scale).max())}
        print("%-24s %-14s %-12.2e largest difference over the largest entry of the column" % (k, a[k].shape, (d / scale).max()))
    for k in ("C", "F", "A", "V_stat", "V_m", "V_tot"):
        sc = np.sqrt(np.outer(np.abs(np.diag(a[k])), np.abs(np.diag(a[k]))))
        d = float(np.max(np.abs(a[k] - b[k]) / np.where(sc > 0, sc, 1.0)))
        out["rows"][k] = {"max_abs_diff_over_sqrt_of_diagonals": d}
        print("%-24s %-14s %-12.2e largest difference over sqrt(diag_i diag_j)" % (k, a[k].shape, d))
    for k in ("delivered", "rho"):
        d = float(np.max(np.abs(a[k] / b[k] - 1.0)))
        out["rows"][k] = {"max_rel_diff": d}
        print("%-24s %-14s %-12.2e largest relative difference" % (k, a[k].shape, d))
    for k in ("theta_hat", "m", "pull"):
        d = np.abs(a[k] - b[k]) / (err if k != "pull" else 1.0)
        out["rows"][k] = {"max_abs_diff_in_errors": float(d.max()), "per_parameter": d.tolist()}
        print("%-24s %-14s %-12.2e largest difference in units of sqrt(V_tot)" % (k, a[k].shape, d.max()))
    for k in ("n_fits", "m_n_fits"):
        out["rows"][k] = {"first": int(a[k]), "second": int(b[k])}
        print("%-24s %-14s %s against %s" % (k, "", int(a[k]), int(b[k])))
    out["rows"]["chi2"] = {"first": float(a["chi2"]), "second": float(b["chi2"])}
    print("%-24s %-14s %.4f against %.4f" % ("chi2", "", float(a["chi2"]), float(b["chi2"])))
    out["rho_first"], out["delivered_over_prior_first"] = a["rho"].tolist(), (a["delivered"] / a["prior"]).tolist()
    json.dump(out, open(os.path.join(HERE, "compare_answers.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "second", "answers.npz"))
