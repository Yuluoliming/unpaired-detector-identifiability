# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the network version on the plane of thesis Figure 4.1.

Ziqing, 2026-11-28: can the theory value of the network version be computed and put on that figure?
What is computed: the linear forecast of the probe of 2026-11-27 (320 coefficients: scale and charge-dependent
offset in eight |eta| bins with azimuthal harmonics to order 4, resolution stretch with three pT functions,
energy loss), at the data's sample size, statistical part only.  On the plane of Figure 4.1 the two axes become
the MEAN of the constant-in-azimuth, even-in-eta offset coefficients over the four barrel bins and over the four
endcap bins (an unweighted mean; if the four are equal it is the layer's d of that group).
The model sample is six times smaller than the data, and its noise in the derivatives adds false information.
Three estimates are given: each reference model alone (optimistic), and the cross product of the two with
negative eigenvalues set to zero (no false information on average; my best estimate).

Written before looking (2026-11-28, 01:10):
 N0  check: restricted to the twelve sums, the same code gives errors of d within 5% of the formal G3-r
     statistical part (1.34e-4 and 1.38e-4; another sample, so not identical).
 N1  network version, cross product: error of the barrel mean between 1 and 3 times the twelve-parameter one,
     and the same for the endcap mean.
 N2  each reference model alone gives a smaller error than the cross product.

usage: python -B d_plane.py <sandbox run folder with parts/config_D.npz>
"""
import json
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def describe(cov):
    s = np.sqrt(np.diag(cov))
    return {"sd_barrel": float(s[0]), "sd_endcap": float(s[1]), "correlation": float(cov[0, 1] / s[0] / s[1]),
            "sd_difference": float(np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))}


def posterior(Ja, Jb, cho, prior, clip):
    F = Ja.T @ sla.cho_solve(cho, Jb)
    Fw = 0.5 * (F + F.T) * np.outer(prior, prior)
    lam, V = np.linalg.eigh(Fw)
    n_neg = int(np.sum(lam < -1.0 / 9.0))
    if clip:
        lam = np.clip(lam, 0.0, None)
    S = (V / (lam + 1.0)) @ V.T
    return S * np.outer(prior, prior), n_neg


def main():
    run = sys.argv[1]
    z = np.load(os.path.join(HERE, "jacobians.npz"), allow_pickle=True)
    J1, J2, labels, prior = z["J1"], z["J2"], [str(x) for x in z["labels"]], z["prior"]
    cfg = np.load(os.path.join(run, "parts", "config_D.npz"), allow_pickle=True)
    cho = sla.cho_factor(np.asarray(cfg["C"], dtype=np.float64))
    prior12 = np.asarray(cfg["prior"], dtype=np.float64)
    pick = lambda bins: np.array([1.0 if l in ["d_eta%d_cos0" % k for k in bins] else 0.0 for l in labels])
    t_bar, t_end = pick(range(0, 4)), pick(range(4, 8))
    assert t_bar.sum() == 4 and t_end.sum() == 4
    L = np.stack([t_bar / 4.0, t_end / 4.0])
    res = {"n_coefficients": len(labels), "prior_of_the_offset_coefficients": {"barrel": float(prior[t_bar > 0][0]), "endcap": float(prior[t_end > 0][0])}}

    # N0: the twelve-parameter layer through the same code (directions = the library's own J)
    J12 = np.asarray(cfg["J"], dtype=np.float64)
    F12 = J12.T @ sla.cho_solve(cho, J12) + np.diag(1.0 / prior12 ** 2)
    c12 = np.linalg.inv(F12)[np.ix_([4, 10], [4, 10])]
    res["twelve_parameters_same_code"] = describe(c12)
    Td = np.stack([t_bar, t_end], axis=1)
    rel = [float(np.linalg.norm(J1 @ Td[:, i] - J12[:, [4, 10][i]]) / np.linalg.norm(J12[:, [4, 10][i]])) for i in (0, 1)]
    res["check_sum_of_four_against_library_J_relative_difference"] = rel
    print("twelve parameters, same code:", json.dumps({k: "%.3e" % v if k != "correlation" else "%.3f" % v for k, v in res["twelve_parameters_same_code"].items()}))
    print("sum of the four coefficients against the library's derivative, relative difference:", ["%.3f" % x for x in rel])

    for name, (a, b, clip) in {"reference_model_1_alone": (J1, J1, False), "reference_model_2_alone": (J2, J2, False),
                               "cross_product_negative_eigenvalues_set_to_zero": (J1, J2, True)}.items():
        S, n_neg = posterior(a, b, cho, prior, clip)
        c = L @ S @ L.T
        res[name] = dict(describe(c), eigenvalues_below_minus_one_ninth=n_neg)
        print("%-48s" % name, json.dumps({k: ("%.3e" % v if k.startswith("sd") else v if isinstance(v, int) else "%.3f" % v) for k, v in res[name].items()}))
        if clip:
            # how much of the mean's error is the prior: the same with the prior of every coefficient three times wider
            S3, _ = posterior(a, b, cho, 3.0 * prior, clip)
            res["cross_product_prior_three_times_wider"] = describe(L @ S3 @ L.T)
            print("%-48s" % "cross product, priors three times wider", json.dumps({k: "%.3e" % v if k.startswith("sd") else "%.3f" % v for k, v in res["cross_product_prior_three_times_wider"].items()}))
            np.save(os.path.join(HERE, "d_plane_covariance_cross.npy"), c)
    with open(os.path.join(HERE, "d_plane.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
