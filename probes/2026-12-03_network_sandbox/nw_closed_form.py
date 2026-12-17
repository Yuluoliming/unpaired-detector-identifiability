# -*- coding: utf-8 -*-
"""The closed-form answer the network must reproduce, and where the data fix the fields (probe; CPU; world M).

With the linear response of the sandbox and Gaussian priors in function space, the problem the network is trained on
has an exact solution: the fields on the fine grid (48 x 96 values of E and of O, 9,216 numbers) are
    x = (A' W A + P_bin + P_smooth)^-1 A' W y ,
A = the rows' response to every fine-grid value (a row's prediction is an average of the field over its muons, so A
is counted from the pairs), P_bin = the prior on the 8 x 12 bin averages, P_smooth = the smoothness prior of
nw_smooth.py at correlation length ELL.  No training, no seed.  Two uses:
  1. a known answer for the network (same rows, same priors, same noise copies as nw_path.py): a network that
     differs from it is doing something else than the stated loss and priors;
  2. the posterior covariance, which the network does not give: for every grid point, the error of the field and its
     ratio to the prior's width there, i.e. the three tiers (0.316, 0.949) as a map.
The one thing the closed form does not have is the network's own smoothness between grid points (the fields are
piecewise constant on the 0.1 x 3.75 degree cells here).

Written before the run (2026-12-03; probability):
  CF1 (0.6)  at ELL = 0.25 the closed form's held-out chi2 is within 30 of the network's 3,764.8.
  CF2 (0.6)  its O correlates with the truth on the fine grid within 0.02 of the network's 0.903.
  CF3 (0.5)  the held-out chi2 picks the same ELL as for the network (0.25).
usage: python -B nw_closed_form.py -> nw_closed_form.json, nw_closed_form.npz
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_phi_map"))
import map_analyse as M  # noqa: E402

CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_pairs_B0.npz"
NE, NP, NG = 48, 96, 48 * 96
ELLS = (0.5, 0.25, 0.125, 0.0625)
ETA_C = -2.4 + (np.arange(NE) + 0.5) * 0.1


def corr(a, b):
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))), float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b)))


def design(R):
    """(n_rows, 2 NG): the rows' response to the fine-grid values of E and O, from the pairs."""
    binid = ((R.iep * M.NP + R.jp) * M.NE + R.ien) * M.NP + R.jn
    lut = np.full(M.NE * M.NP * M.NE * M.NP, -1, dtype=np.int64)
    lut[binid] = np.arange(R.n)
    z = np.load(CACHE)
    rid = lut[z["row"].astype(np.int64)]
    ok = (rid >= 0) & (np.arange(rid.size) % 2 == 0)             # the pairs nw_train.Problem uses
    rid, w = rid[ok], z["w"][ok].astype(np.float64)
    cell = lambda e, p: np.clip(np.floor((e + 2.4) / 0.1).astype(np.int64), 0, NE - 1) * NP + np.clip(np.floor((p + np.pi) / (2 * np.pi / NP)).astype(np.int64), 0, NP - 1)
    cp, cn = cell(z["eta_p"][ok].astype(np.float64), z["phi_p"][ok].astype(np.float64)), cell(z["eta_n"][ok].astype(np.float64), z["phi_n"][ok].astype(np.float64))
    fp, fn = z["f_p"][ok].astype(np.float64), z["f_n"][ok].astype(np.float64)
    A = np.zeros((R.n, 2 * NG))
    np.add.at(A, (rid, cp), w)
    np.add.at(A, (rid, cn), w)
    np.add.at(A, (rid, NG + cp), w * fp)
    np.add.at(A, (rid, NG + cn), -w * fn)
    wsum = np.bincount(rid, weights=w, minlength=R.n)
    return A * (0.5 * R.Dg / np.maximum(wsum, 1e-300))[:, None]


def priors(ell):
    """P_bin and P_smooth as (2 NG, 2 NG) matrices."""
    sO = np.where(np.abs(ETA_C) < 1.2, 2e-3, 8e-3)
    sE = np.full(NE, 2e-3)
    Pb = np.zeros((2 * NG, 2 * NG))
    Ps = np.zeros((2 * NG, 2 * NG))
    idx = np.arange(NG).reshape(NE, NP)
    le, lp, de, dp = 0.6 * ell, (np.pi / 6.0) * ell, 0.1, 2.0 * np.pi / NP
    for off, s in ((0, sE), (NG, sO)):
        for be in range(8):
            for bp in range(12):
                cells = off + idx[be * 6:(be + 1) * 6, bp * 8:(bp + 1) * 8].reshape(-1)
                sc = s[be * 6]                                   # the bin's scale (constant inside an |eta| group)
                Pb[np.ix_(cells, cells)] += (1.0 / cells.size) ** 2 / sc ** 2
        # differences in eta
        a, b = off + idx[1:].reshape(-1), off + idx[:-1].reshape(-1)
        wgt = np.repeat(1.0 / (0.5 * (s[1:] + s[:-1]) * de / le) ** 2, NP)
        for i, j, v in ((a, a, wgt), (b, b, wgt), (a, b, -wgt), (b, a, -wgt)):
            np.add.at(Ps, (i, j), v)
        # differences in phi (periodic)
        a, b = off + idx.reshape(-1), off + np.roll(idx, 1, axis=1).reshape(-1)
        wgt = np.repeat(1.0 / (s * dp / lp) ** 2, NP)
        for i, j, v in ((a, a, wgt), (b, b, wgt), (a, b, -wgt), (b, a, -wgt)):
            np.add.at(Ps, (i, j), v)
    return Pb, Ps


def main():
    t0 = time.time()
    R = M.Rows()
    cmap = np.load(os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    A = design(R)
    Aw, _ = R.white(A, R.y)
    sw = np.sqrt(R.w)
    dm = lambda y: M.demean(y, R.w, R.g, R.G) * sw
    y_m, sig = R.cols["lam"], np.sqrt(R.e2)
    yA = dm(y_m + np.random.default_rng(20261236).standard_normal(R.n) * sig)
    yB = dm(y_m + np.random.default_rng(20261237).standard_normal(R.n) * sig)
    AtA, Aty = Aw.T @ Aw, Aw.T @ yA
    print("design %s built in %.0f s" % (A.shape, time.time() - t0), flush=True)
    net = {0.5: (3947.1, 0.885), 0.25: (3764.8, 0.903), 0.125: (3769.4, 0.906), 0.0625: (3822.8, 0.864)}       # nw_path.json
    out = {"label": "probe, sandbox; closed world", "ells": {}}
    keep = {}
    for ell in ELLS:
        Pb, Ps = priors(ell)
        H = AtA + Pb + Ps
        x = np.linalg.solve(H, Aty)
        pred = Aw @ x
        E, O = x[:NG].reshape(NE, NP), x[NG:].reshape(NE, NP)
        c_f, d_f = corr(O, cmap)
        cE = E - E.mean(axis=1, keepdims=True)
        cO = O - O.mean(axis=1, keepdims=True)
        rec = {"chi2_train": float(np.sum((yA - pred) ** 2)), "chi2_val": float(np.sum((yB - pred) ** 2)), "corr_fine": c_f, "rms_diff_over_truth": d_f,
               "rms_E_over_rms_O": float(np.sqrt(np.mean(cE ** 2)) / np.sqrt(np.mean(cO ** 2))), "network_val": net[ell][0], "network_corr_fine": net[ell][1]}
        out["ells"][str(ell)] = rec
        keep[ell] = (x, H, Pb + Ps)
        print("ELL %-7g closed form: train %.1f  held-out %.1f | O against the truth, fine grid %.3f | rms(E)/rms(O) %.3f   || network: held-out %.1f, fine grid %.3f   (%.0f s)"
              % (ell, rec["chi2_train"], rec["chi2_val"], c_f, rec["rms_E_over_rms_O"], net[ell][0], net[ell][1], time.time() - t0), flush=True)
    best = min(ELLS, key=lambda e: out["ells"][str(e)]["chi2_val"])
    out["best_ell"] = best
    # the posterior at the chosen ELL: error of every grid value and its ratio to the prior's width there
    x, H, P = keep[best]
    post = np.linalg.inv(H)
    prior_cov = np.linalg.inv(P)
    sd_post, sd_prior = np.sqrt(np.diag(post)), np.sqrt(np.diag(prior_cov))
    rho = sd_post / sd_prior
    tiers = lambda r: {"data": int((r <= 0.316).sum()), "partial": int(((r > 0.316) & (r < 0.949)).sum()), "prior": int((r >= 0.949).sum())}
    # the same after removing the phi-mean of each eta row (the rows do not fix it)
    # (the projector is block-diagonal, one 96 x 96 block per eta row; the first version of this script wrote it as a
    #  three-operand einsum over 4,608^3 terms and was stopped after 18 minutes -- same numbers, computed by blocks)
    Tb = np.eye(NP) - 1.0 / NP
    def centred_sd(C, off):
        o = np.empty(NG)
        for r in range(NE):
            sl = slice(off + r * NP, off + (r + 1) * NP)
            o[r * NP:(r + 1) * NP] = np.diag(Tb @ C[sl, sl] @ Tb)
        return np.sqrt(np.clip(o, 0, None))
    sdc = {("post", "E"): centred_sd(post, 0), ("post", "O"): centred_sd(post, NG), ("prior", "E"): centred_sd(prior_cov, 0), ("prior", "O"): centred_sd(prior_cov, NG)}
    rho_c = {"E": sdc[("post", "E")] / sdc[("prior", "E")], "O": sdc[("post", "O")] / sdc[("prior", "O")]}
    # the same question for the 8 x 12 bin averages (what the rows resolve): B maps the fine grid to bin averages
    B = np.zeros((96, NG))
    for be in range(8):
        for bp in range(12):
            B[be * 12 + bp, np.arange(NG).reshape(NE, NP)[be * 6:(be + 1) * 6, bp * 8:(bp + 1) * 8].reshape(-1)] = 1.0 / 48.0
    Tbin = np.kron(np.eye(8), np.eye(12) - 1.0 / 12.0)
    def bin_sd(C, off):
        return np.sqrt(np.clip(np.diag(Tbin @ (B @ C[off:off + NG, off:off + NG] @ B.T) @ Tbin), 0, None))
    sdb = {("post", "E"): bin_sd(post, 0), ("post", "O"): bin_sd(post, NG), ("prior", "E"): bin_sd(prior_cov, 0), ("prior", "O"): bin_sd(prior_cov, NG)}
    rho_b = {"E": sdb[("post", "E")] / sdb[("prior", "E")], "O": sdb[("post", "O")] / sdb[("prior", "O")]}
    # Second denominator (added after the first complete run, 2026-12-03, before looking at any tier on the chain):
    # the prior above is "bin averages AND smoothness".  The smoothness layer is a regulariser whose strength is
    # chosen on held-out rows; in a membrane prior the variance between two points grows only with the logarithm of
    # their distance, so at ELL = 0.25 it alone holds a bin average (phi-mean removed) to about 0.3 of the bin
    # scale.  The scale with a stated origin is the bin scale itself (2e-3; 8e-3 for O beyond |eta| 1.2: the rms
    # of the simulated map in the two groups, the family's own prior widths for c and s).  So the tier of a bin
    # average is also read against that scale, times sqrt(1 - 1/12) for the removed phi-mean.
    s_bin = {"E": np.full(96, 2e-3), "O": np.repeat(np.where(np.isin(np.arange(8), (2, 3, 4, 5)), 2e-3, 8e-3), 12)}
    rho_s = {k: sdb[("post", k)] / (s_bin[k] * np.sqrt(1.0 - 1.0 / 12.0)) for k in ("E", "O")}
    # is the posterior honest?  the truth against the estimate, in posterior errors (world M: O = cmap, E = 0)
    E_hat, O_hat = x[:NG].reshape(NE, NP), x[NG:].reshape(NE, NP)
    cen = lambda a: a - a.mean(axis=1, keepdims=True)
    binned = lambda a: a.reshape(8, 6, 12, 8).mean(axis=(1, 3))
    pulls = {"cells_O": (cen(O_hat) - cen(cmap)).reshape(-1) / sdc[("post", "O")], "cells_E": cen(E_hat).reshape(-1) / sdc[("post", "E")],
             "bins_O": (cen(binned(O_hat)) - cen(binned(cmap))).reshape(-1) / sdb[("post", "O")], "bins_E": cen(binned(E_hat)).reshape(-1) / sdb[("post", "E")]}
    truth_in_prior_sd = float(np.sqrt(np.mean((cen(binned(cmap)).reshape(-1) / sdb[("prior", "O")]) ** 2)))
    out["posterior"] = {"ell": best, "pointwise": {"E": tiers(rho[:NG]), "O": tiers(rho[NG:])},
                        "pointwise_phi_mean_removed": {k: tiers(v) for k, v in rho_c.items()},
                        "bin_averages_phi_mean_removed": {k: tiers(v) for k, v in rho_b.items()},
                        "median_rho_bin_O": float(np.median(rho_b["O"])), "median_rho_bin_E": float(np.median(rho_b["E"])),
                        "bin_averages_against_the_bin_scale": {k: tiers(v) for k, v in rho_s.items()},
                        "median_rho_bin_scale_O": float(np.median(rho_s["O"])), "median_rho_bin_scale_E": float(np.median(rho_s["E"])),
                        "bin_error_O_inner": float(np.median(sdb[("post", "O")].reshape(8, 12)[2:6])), "bin_error_O_outer": float(np.median(sdb[("post", "O")].reshape(8, 12)[[0, 1, 6, 7]])),
                        "bin_error_E": float(np.median(sdb[("post", "E")])),
                        "bin_prior_full_O_inner": float(np.median(sdb[("prior", "O")].reshape(8, 12)[2:6])), "bin_prior_full_O_outer": float(np.median(sdb[("prior", "O")].reshape(8, 12)[[0, 1, 6, 7]])),
                        "truth_bins_in_full_prior_sd_rms": truth_in_prior_sd,
                        "pull_width": {k: float(v.std()) for k, v in pulls.items()}, "pull_mean": {k: float(v.mean()) for k, v in pulls.items()},
                        "median_error_O_inner": float(np.median(sdc[("post", "O")].reshape(NE, NP)[np.abs(ETA_C) < 1.2])),
                        "median_error_O_outer": float(np.median(sdc[("post", "O")].reshape(NE, NP)[np.abs(ETA_C) >= 1.2])),
                        "median_rho_O_inner": float(np.median(rho_c["O"].reshape(NE, NP)[np.abs(ETA_C) < 1.2])),
                        "median_rho_O_outer": float(np.median(rho_c["O"].reshape(NE, NP)[np.abs(ETA_C) >= 1.2])),
                        "median_rho_E": float(np.median(rho_c["E"]))}
    p = out["posterior"]
    print("chosen ELL %g. Grid values by tier (posterior error / prior width, phi-mean of each eta row removed): O %s ; E %s" % (best, p["pointwise_phi_mean_removed"]["O"], p["pointwise_phi_mean_removed"]["E"]))
    print("  median error of a grid value of O: %.2e inside |eta| 1.2, %.2e beyond ; median ratio to the prior: %.3f and %.3f ; for E %.3f"
          % (p["median_error_O_inner"], p["median_error_O_outer"], p["median_rho_O_inner"], p["median_rho_O_outer"], p["median_rho_E"]))
    print("  the 96 bin averages (8 x 12, phi-mean removed) by tier: O %s (median ratio %.3f) ; E %s (median ratio %.3f)"
          % (p["bin_averages_phi_mean_removed"]["O"], p["median_rho_bin_O"], p["bin_averages_phi_mean_removed"]["E"], p["median_rho_bin_E"]))
    print("  against the bin scale (2e-3; 8e-3 for O beyond |eta| 1.2): O %s (median ratio %.3f) ; E %s (median ratio %.3f)"
          % (p["bin_averages_against_the_bin_scale"]["O"], p["median_rho_bin_scale_O"], p["bin_averages_against_the_bin_scale"]["E"], p["median_rho_bin_scale_E"]))
    print("  error of a bin average: O %.2e inside |eta| 1.2, %.2e beyond ; E %.2e.  The full prior alone holds a bin average of O to %.2e and %.2e ; the truth's bin averages are %.1f of that (rms)"
          % (p["bin_error_O_inner"], p["bin_error_O_outer"], p["bin_error_E"], p["bin_prior_full_O_inner"], p["bin_prior_full_O_outer"], p["truth_bins_in_full_prior_sd_rms"]))
    print("  truth minus estimate in posterior errors, width: bins of O %.2f, bins of E %.2f, cells of O %.2f, cells of E %.2f"
          % (p["pull_width"]["bins_O"], p["pull_width"]["bins_E"], p["pull_width"]["cells_O"], p["pull_width"]["cells_E"]))
    r25 = out["ells"]["0.25"]
    out["tests"] = {"CF1": bool(abs(r25["chi2_val"] - 3764.8) < 30), "CF2": bool(abs(r25["corr_fine"] - 0.903) < 0.02), "CF3": bool(best == 0.25)}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nw_closed_form.npz"), E=x[:NG].reshape(NE, NP), O=x[NG:].reshape(NE, NP), rho_O=rho_c["O"].reshape(NE, NP),
             rho_E=rho_c["E"].reshape(NE, NP), sd_O=sdc[("post", "O")].reshape(NE, NP), sd_O_prior=sdc[("prior", "O")].reshape(NE, NP),
             rho_bin_O=rho_b["O"].reshape(8, 12), rho_bin_E=rho_b["E"].reshape(8, 12), cmap=cmap)
    json.dump(out, open(os.path.join(HERE, "nw_closed_form.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
