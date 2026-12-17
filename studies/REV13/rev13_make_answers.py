# -*- coding: utf-8 -*-
"""REV13: assemble answers.npz and print the numbers used in the report."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

import rev13_lib as L

OUT = os.path.dirname(os.path.abspath(__file__))

TAGS = ["K_zero_0", "K_a_g0_1_3", "K_kappa_g1_2_7", "S_d_g0_3_11"]
RUNS = ["K_a_g0_1", "S_d_g0_3"]


def main():
    answers = {}
    print("=== the four pseudo-experiments ===")
    for tag in TAGS:
        d = np.load(os.path.join(OUT, "part_%s.npz" % tag), allow_pickle=False)
        theta = np.asarray(d["theta_hat"], float)
        pull = np.asarray(d["pull"], float)
        S_obs = np.asarray(d["S_obs"], float)
        S0 = np.asarray(d["S_model_at_zero"], float)
        nf = int(np.count_nonzero(~np.isfinite(S_obs)) + np.count_nonzero(~np.isfinite(S0))
                 + np.count_nonzero(~np.isfinite(theta)) + np.count_nonzero(~np.isfinite(pull)))
        n_fits = int(d["n_fits"])
        chi2 = float(d["chi2"])
        n_stat = int(d["n_statistics"])
        conv = bool(d["converged"])
        inside = bool(d["first_step_inside_two_prior"])
        first = np.asarray(d["first_step_over_prior"], float)
        names = [str(x) for x in d["parameter_names"]]
        answers["S_obs_%s" % tag] = S_obs
        answers["S_model_at_zero_%s" % tag] = S0
        answers["theta_hat_%s" % tag] = theta
        answers["n_fits_%s" % tag] = np.int64(n_fits)
        answers["chi2_%s" % tag] = np.float64(chi2)
        answers["pull_%s" % tag] = pull
        print("%-16s statistics %d, n_fits %d, converged %s, chi2 %.6f (chi2/(n-12) %.4f)"
              % (tag, n_stat, n_fits, conv, chi2, chi2 / (n_stat - 12)))
        print("                 first step / prior: max %.3f (%s); inside 2 prior widths: %s"
              % (first.max(), names[int(np.argmax(first))], inside))
        print("                 non-finite among S_obs/S_model/theta_hat/pull: %d" % nf)
        print("                 pull: %s" % dict(zip(names, ["%+.3f" % v for v in pull])))
        print("                 max |pull| %.3f" % np.abs(pull).max())
        d.close()

    print("")
    print("=== the two expected centres ===")
    for run in RUNS:
        d = np.load(os.path.join(OUT, "part_centre_%s.npz" % run), allow_pickle=False)
        m = np.asarray(d["m"], float)
        nfits = int(d["m_n_fits"])
        conv = bool(d["converged"])
        moves = np.asarray(d["moves_over_sqrtVtot"], float)
        th = np.asarray(d["theta_star"], float)
        names = [str(x) for x in d["parameter_names"]]
        answers["m_%s" % run] = m
        answers["m_n_fits_%s" % run] = np.int64(nfits)
        print("%-10s m_n_fits %d, converged %s, final max|move|/sqrt(V_tot) %.3e"
              % (run, nfits, conv, moves[-1].max()))
        print("           m: %s" % dict(zip(names, ["%.8g" % v for v in m])))
        d.close()
        # the m stored in task.npz is the input of the pull; report the difference
        pe = {"K_a_g0_1": "K_a_g0_1_3", "S_d_g0_3": "S_d_g0_3_11"}[run]
        tk = np.load(os.path.join(L.INPUTS, "pe_" + pe, "task.npz"), allow_pickle=False)
        m_task = np.asarray(tk["m"], float)
        sq = np.asarray(tk["sqrt_diag_V_tot"], float)
        tk.close()
        dm = m - m_task
        print("           m - m(task.npz): max |diff| %.3e  (largest component %s); "
              "in units of sqrt(V_tot): max %.3e"
              % (np.abs(dm).max(), names[int(np.argmax(np.abs(dm)))],
                 np.max(np.abs(dm / sq))))
        print("           (m - theta*)/sqrt(V_tot): %s"
              % dict(zip(names, ["%+.3f" % v for v in (m - th) / sq])))

    keys = sorted(answers)
    print("")
    print("answers: %d arrays" % len(keys))
    for k in keys:
        a = answers[k]
        print("   %-28s shape %-10s %s" % (k, a.shape, a.dtype))
    np.savez(os.path.join(OUT, "answers.npz"), **answers)
    print("written %s" % os.path.join(OUT, "answers.npz"))

    # internal check: for the zero injection, S_obs - S_model(0) against C should be O(1)
    tag = "K_zero_0"
    d = np.load(os.path.join(OUT, "part_%s.npz" % tag), allow_pickle=False)
    diff = np.asarray(d["S_obs"], float) - np.asarray(d["S_model_at_zero"], float)
    d.close()
    tk = np.load(os.path.join(L.INPUTS, "pe_" + tag, "task.npz"), allow_pickle=False)
    C = np.asarray(tk["C"], float)
    tk.close()
    ch = float(diff @ np.linalg.solve(C, diff))
    print("")
    print("check (not an answer): for %s, chi2 of (S_obs - S_model(0)) with C = %.2f "
          "for %d statistics (expected about %d if the ordering and the bin map are right)"
          % (tag, ch, diff.size, diff.size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
