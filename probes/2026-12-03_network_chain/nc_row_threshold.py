# -*- coding: utf-8 -*-
"""What the row threshold and the row size of the route's own statistic cost, on the data side (probe; CPU).

A row is kept when the data's sum of s is at least 100 (and the model's effective number of pairs at least 100).
This script measures what that choice does, from nc_data_Z.npz alone:
  - how many of the 9,216 (eta+, phi+, eta-, phi-) bins are kept and what share of the pairs they hold, for the
    thresholds 50, 100, 200, 400;
  - the rows' errors: median and the central 80 percent, in MeV;
  - how well a row's own spread estimates its error: the relative error of a variance estimated from n pairs is
    sqrt((kurtosis - 1) / n) (kurtosis measured on all pairs together), so the threshold sets how wrong a row's
    weight can be;
  - a check of the folds: chi2 of the ten folds' row means about the all-fold mean, per row, summed (expected
    9 x rows; a fold assignment correlated with anything that moves the mass would show here).

Written before the run (2026-12-03; probability):
  R1 (0.7)  at threshold 100 the kept rows hold at least 97 percent of the pairs.
  R2 (0.6)  the fold check's chi2 per degree of freedom is between 0.97 and 1.03.
Run 1: R1 not met (95.57 percent), R2 not met (0.9626 for 36,486 degrees of freedom, five standard errors below 1).
The fold check of run 1 took a fold's error from sum(s x^2) / sum(s), which is not the variance of an s-weighted
mean: that one carries s^2, and near the window's edges s^2 < s exactly where (x - mean)^2 is largest.  Added before
run 2, judged next to R2 (which stays as written):
  R2' (0.7) with the s^2 moments (the estimator nc_chain.data_rows uses) the fold check gives 0.985 to 1.015.
usage: python -B nc_row_threshold.py -> nc_row_threshold.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = np.load(os.path.join(HERE, "nc_data_Z.npz"))["sums"]          # (10, 9216, 6): s, s x, s x^2, s^2, s^2 x, s^2 x^2
    tot = d.sum(axis=0)
    s0, s1, s2, t0, t1, t2 = (tot[:, k] for k in range(6))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / s0
        var_mean = (t2 - 2 * mean * t1 + mean * mean * t0) / (s0 * s0)
    out = {"sum_s": float(s0.sum()), "n_bins": int(s0.size), "n_bins_nonempty": int((s0 > 0).sum()), "thresholds": {}}
    # the spread and the kurtosis of the mass inside the window, all pairs together (per-row means removed is a
    # small change: the rows' means differ by far less than the 2.9 GeV spread)
    S0, S1, S2 = s0.sum(), s1.sum(), s2.sum()
    sd_all = float(np.sqrt(S2 / S0 - (S1 / S0) ** 2))
    out["sd_of_mass_in_window_GeV"] = sd_all
    for thr in (50, 100, 200, 400):
        ok = s0 >= thr
        err = np.sqrt(var_mean[ok]) * 1e3
        out["thresholds"][str(thr)] = {"rows": int(ok.sum()), "share_of_pairs": float(s0[ok].sum() / s0.sum()),
                                       "median_pairs_per_row": float(np.median(s0[ok])), "row_error_MeV_median": float(np.median(err)),
                                       "row_error_MeV_p10": float(np.percentile(err, 10)), "row_error_MeV_p90": float(np.percentile(err, 90)),
                                       "largest_row_error_MeV": float(err.max())}
        r = out["thresholds"][str(thr)]
        print("threshold %3d: %4d rows, %.2f%% of the pairs, median %4.0f pairs per row ; row error median %.0f MeV (10%% %.0f, 90%% %.0f, largest %.0f)"
              % (thr, r["rows"], 100 * r["share_of_pairs"], r["median_pairs_per_row"], r["row_error_MeV_median"], r["row_error_MeV_p10"], r["row_error_MeV_p90"], r["largest_row_error_MeV"]))
    # how well n pairs estimate a row's variance: needs the fourth moment, which the sums do not hold; bound it with
    # a flat distribution over the window (kurtosis 1.8) and a Gaussian (3): relative error sqrt((k - 1) / n)
    out["relative_error_of_a_row_variance"] = {str(n): {"flat": float(np.sqrt(0.8 / n)), "gaussian": float(np.sqrt(2.0 / n))} for n in (50, 100, 200, 400)}
    print("relative error of a row's own variance estimate (flat to Gaussian shape): " + " ; ".join(
        "n = %d: %.0f%% to %.0f%%" % (n, 100 * np.sqrt(0.8 / n), 100 * np.sqrt(2.0 / n)) for n in (50, 100, 200, 400)))
    # folds
    ok = s0 >= 100
    f0, f1, f2 = d[:, ok, 0], d[:, ok, 1], d[:, ok, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        fm = f1 / f0
        v_pair = (s2[ok] / s0[ok] - mean[ok] ** 2)                      # per-pair spread of the row (s-weighted)
        chi = np.where(f0 > 0, (fm - mean[ok][None, :]) ** 2 * f0 / v_pair[None, :], 0.0)
    dof = int((f0 > 0).sum() - ok.sum())
    out["folds"] = {"chi2": float(chi.sum()), "dof": dof, "chi2_per_dof": float(chi.sum() / dof), "fold_sums": [float(v) for v in d[:, :, 0].sum(axis=1)]}
    print("folds: chi2 of the folds' row means about the row mean %.1f for %d degrees of freedom (%.4f) ; pairs per fold %s"
          % (chi.sum(), dof, chi.sum() / dof, " ".join("%.0f" % v for v in d[:, :, 0].sum(axis=1))))
    # the same with the variance of an s-weighted mean (s^2 moments), scaled from the whole row to the fold's size
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_b = np.where(f0 > 0, (fm - mean[ok][None, :]) ** 2 / (var_mean[ok][None, :] * s0[ok][None, :] / f0), 0.0)
    out["folds"].update({"chi2_s2_moments": float(chi_b.sum()), "chi2_per_dof_s2_moments": float(chi_b.sum() / dof),
                         "standard_error_of_chi2_per_dof": float(np.sqrt(2.0 / dof))})
    print("       with the s^2 moments: %.1f (%.4f; one standard error %.4f)" % (chi_b.sum(), chi_b.sum() / dof, np.sqrt(2.0 / dof)))
    out["tests"] = {"R1": bool(out["thresholds"]["100"]["share_of_pairs"] >= 0.97), "R2": bool(0.97 < chi.sum() / dof < 1.03),
                    "R2'": bool(0.985 < chi_b.sum() / dof < 1.015)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "nc_row_threshold.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
