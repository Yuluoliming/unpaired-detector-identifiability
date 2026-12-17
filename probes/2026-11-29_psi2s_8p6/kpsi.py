# -*- coding: utf-8 -*-
"""The model side of 8.6 for psi(2S): what the psi(2S) gun sample, weighted by the v2 chain and passed through the
adopted response, predicts for each cell's window mean mass and window variance, and how much the twelve-parameter
posterior moves those two numbers.

8.6 compares, per (cell, statistic), prediction minus data divided by the total error.  The data side exists
(probes/2026-11-29_psi2s_bg_norm/data_window.json, linear-k background subtraction); this script builds the model side
the way the fit library builds the J/psi model: a pool of weighted rows through kbackend.model_cell_sums, with the
psi(2S) edges and window swapped into the "J" bookkeeping slot, so the cell definitions are the same twelve.

Two choices worth stating before the run:

  (1) the pool is cut wide, m in [3.44, 3.96) on the GENERATOR-LEVEL mass, and the window is applied by the kernel to
      the SMEARED mass.  Cutting at the generator-level window is the mistake kpool_v5.py corrected for J/psi: it
      drops rows that would fluctuate in and keeps rows that fluctuate out, and it moved that window's mean by +0.16
      to +0.35 MeV.
  (2) the adopted theta enters affinely: the model moments at theta are base + J . theta, with J the twelve
      central-difference derivatives at theta = 0 (common random numbers, step 0.1 prior, ktheta.py's convention,
      whose L2 known answer bounds the affine error at 1e-4 GeV in the window mean).

Predictions, written before the run:
  P1  the kernel moves the window mean by less than 1.0 MeV from the weighted generator-level window mean, every cell;
  P2  the same for the variance: within 20 percent, every cell;
  P3  the posterior-induced sd of the model window mean is below 0.05 MeV in every cell, and of the variance below
      1e-4 GeV^2 (the twelve sigma are 0.2 to 7 per mille of their priors);
  P4  the held-out mean test fails in every cell: the data's background-subtracted window mean sits 3 to 7.5 MeV below
      the pole with errors 0.2 to 1.5 MeV, so if the model reproduces the generator-level window mean the pulls exceed
      3 sigma everywhere.  8.6 is not blinded, and saying so before the numbers is the point;
  P5  the data-side variance error is dominated by the template: se(var_s) / var_s above 0.05 in every cell.

usage: python -B kpsi.py       (GPU; PSI_FILES=100, PSI_STRIDE=2, PSI_DERI=3).  Writes kpsi.json.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_fit_library"),
           os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL  # noqa: E402
import kbackend as KB  # noqa: E402
import kpool_compare as KC  # noqa: E402
import kv5 as KV  # noqa: E402

STUDY = "D:/otus_program_data/PSI2S"
RECIPE = os.environ.get("KPSI_RECIPE") or os.path.join(
    ROOT, "probes", "2026-11-29_psi2s_bg_norm", "v2", "psi2s_weight_recipe.npz")
OUTNAME = os.environ.get("KPSI_OUT", "kpsi.json")
DATA_WINDOW = os.path.join(ROOT, "probes", "2026-11-29_psi2s_bg_norm", "data_window.json")
KREPORT = os.path.join(ROOT, "probes", "2026-11-29_fit_library", "kreport.json")
KJOINT = os.path.join(ROOT, "probes", "2026-11-29_fit_library", "kjoint.json")

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
WIN = (3.5661, 3.8061)
MWIDE = (3.44, 3.96)
LO_CUT, HI_CUT = 7.5, 12.5
EDGES = np.arange(3.44, 3.9601, 0.005)
NAMES = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
PRIORS = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])


def read_file(path, rec, stride):
    """One PSI2S file: the pairs the pool keeps (weight above zero), with the generator-level mass and cell."""
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(COLS))
    lo = np.minimum(a[:, 3], a[:, 7])
    hi = np.maximum(a[:, 3], a[:, 7])
    keep = (a[:, 0] >= MWIDE[0]) & (a[:, 0] < MWIDE[1]) & (lo >= LO_CUT) & (hi >= HI_CUT)
    take = np.flatnonzero(keep)[::stride]
    a = a[take].astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(COLS)}
    v["q1"], v["q2"] = -v["q1"], -v["q2"]
    d = KC.P1.derived(v)
    ok = np.isin(d["cell"], KC.P1.ONIA)
    M = {k: x[ok] for k, x in v.items()}
    for k, x in d.items():
        M[k] = x[ok]
    M["mass"] = M["m"]
    M["pt_pre"] = M["pt_onium"]
    M["absy_pre"] = np.abs(M["y_onium"])
    w = KV.weights_v5(M, rec)
    return M, w, np.flatnonzero(w > 0)


def main():
    t0 = time.time()
    n_files = int(os.environ.get("PSI_FILES", "100"))
    stride = int(os.environ.get("PSI_STRIDE", "2"))
    dstride = int(os.environ.get("PSI_DERI", "3"))
    rec = np.load(RECIPE)
    out = {"n_files": n_files, "stride": stride, "deriv_stride": dstride, "window": list(WIN),
           "pool_edges": [float(EDGES[0]), float(EDGES[-1]), float(EDGES[1] - EDGES[0])], "names": list(NAMES)}

    # --- the pool and the generator-level reference moments
    files = sorted(glob.glob(os.path.join(STUDY, "hi_*.bin")))[:n_files]
    parts, ws, gen_acc = {}, [], {}
    n_read = n_kept = 0
    for i, p in enumerate(files):
        M, w, keep = read_file(p, rec, stride)
        n_read += int(M["mass"].size)
        if keep.size:
            n_kept += int(keep.size)
            pool = KC.pool_of(M, keep)
            # pool_of lays each key out as one muon block followed by the other; concatenating
            # whole per-file blocks across files would pair muon 1 of one file with muon 2 of another
            # (that is what made the first pass see 0.3 per cent of the weights). Keep the two
            # blocks apart and put all first-muon blocks before all second-muon blocks.
            nf = int(pool["n"])
            for k, v in pool.items():
                if k == "n":
                    continue
                slot = parts.setdefault(k, [[], []])
                slot[0].append(v[:nf])
                slot[1].append(v[nf:])
            ws.append(w[keep])
            mass, cell = M["mass"][keep], M["cell"][keep]
            inwin = (mass >= WIN[0]) & (mass < WIN[1])
            for c in KC.P1.ONIA:
                k = inwin & (cell == c)
                if not k.any():
                    continue
                ww, mm = w[keep][k], mass[k]
                t = gen_acc.setdefault(int(c), np.zeros(4))
                t[0] += k.sum()
                t[1] += ww.sum()
                t[2] += (ww * mm).sum()
                t[3] += (ww * mm * mm).sum()
        if (i + 1) % 20 == 0:
            print("%d/%d files, %d rows, %d kept, %.0f s" % (i + 1, len(files), n_read, n_kept, time.time() - t0),
                  flush=True)
    pool = {k: np.concatenate([np.concatenate(lo), np.concatenate(hi)]) for k, (lo, hi) in parts.items()}
    pool["n"] = int(pool["q"].size // 2)
    w = np.concatenate(ws)
    gen = {}
    for c, t in gen_acc.items():
        mean = t[2] / t[1]
        gen[c] = {"n": int(t[0]), "sum_w": float(t[1]), "mean": float(mean), "var": float(t[3] / t[1] - mean * mean)}
    print("pool %d pairs, weight sum %.1f, %d files, %.0f s"
          % (pool["n"], float(w.sum()), len(files), time.time() - t0), flush=True)

    # --- the kernel: base at theta = 0 on the whole pool, then the twelve derivatives on a strided subset
    saved = BL.SETUP["J"]
    BL.SETUP["J"] = {"edges": EDGES, "win": np.array(WIN), "cells": BL.ALL_J}
    try:
        base_sums, meta = KB.model_cell_sums("J", None, pool, w)
        base = KB.moments(base_sums, "J")
        # the effective number of weighted pairs per cell: (sum w)^2 / sum w^2, the second sum from
        # the same kernel with w^2 in place of w
        sq_sums, _ = KB.model_cell_sums("J", None, pool, w * w)
        neff = {c: (base[c]["n"] ** 2) / max(sq_sums[c]["n_win"], 1e-12) for c in base}
        idx = np.arange(0, pool["n"], dstride)
        sub_sums, _ = KB.model_cell_sums("J", None, pool, w, idx=idx)
        sub = KB.moments(sub_sums, "J")
        der = {}
        for k in range(12):
            h = 0.1 * PRIORS[k]
            tp = np.zeros(12)
            tm = np.zeros(12)
            tp[k], tm[k] = h, -h
            sp, _ = KB.model_cell_sums("J", None, pool, w, tp, idx=idx)
            sm, _ = KB.model_cell_sums("J", None, pool, w, tm, idx=idx)
            mp, mm_ = KB.moments(sp, "J"), KB.moments(sm, "J")
            der[k] = {int(c): {"mean": float((mp[c]["mean"] - mm_[c]["mean"]) / (2.0 * h)),
                               "var": float((mp[c]["var"] - mm_[c]["var"]) / (2.0 * h))} for c in mp}
            print("derivative %2d %-8s mean % .4e var % .4e  (%.0f s)"
                  % (k, NAMES[k], max(abs(der[k][c]["mean"]) for c in der[k]),
                     max(abs(der[k][c]["var"]) for c in der[k]), time.time() - t0), flush=True)
    finally:
        BL.SETUP["J"] = saved

    kj = json.load(open(KJOINT))
    theta = np.asarray(kj["par"][:12], dtype=np.float64)
    kr = json.load(open(KREPORT))
    C = np.asarray(kr["cov_theta"], dtype=np.float64)
    out["theta"] = theta.tolist()
    out["cov_theta_diag"] = np.diag(C).tolist()
    out["pool"] = {"n_pairs": int(pool["n"]), "weight_sum": float(w.sum()), "rows_read": n_read, "rows_kept": n_kept,
                   "meta": meta}

    dw = json.load(open(DATA_WINDOW))
    data = dw["cells"]
    cells = {}
    for c in sorted(base):
        if c not in gen:
            continue
        d = data.get(str(c))
        if d is None or "lin" not in d:
            continue
        lin = d["lin"]
        jm = np.array([der[k][c]["mean"] for k in range(12)])
        jv = np.array([der[k][c]["var"] for k in range(12)])
        mean = base[c]["mean"] + float(jm @ theta)
        var = base[c]["var"] + float(jv @ theta)
        sd_mean_post = float(np.sqrt(max(jm @ C @ jm, 0.0)))
        sd_var_post = float(np.sqrt(max(jv @ C @ jv, 0.0)))
        nwin = neff[c]
        sd_mean_stat = float(np.sqrt(base[c]["var"] / max(nwin, 1.0)))
        sd_var_stat = float(base[c]["var"] * np.sqrt(2.0 / max(nwin, 1.0)))
        # data-side variance error by propagation of the linear-k subtraction:
        # var_s = (n_os var_os - B var_bg) / (n_os - B), with var_os at sqrt(2/(n_os-1)) and the template's
        # var_bg at sqrt(2/(n_ss-1)) (n_ss = the same-sign pairs in the window, the template's own statistics).
        n_os, var_os = float(d["n_os"]), float(d["var_os"])
        B, var_bg = float(lin["B"]), float(lin["var_bg"])
        n_ss = float(d["ss_window_pairs"])
        f_os, f_bg = n_os / (n_os - B), B / (n_os - B)
        se_var_s = float(np.sqrt((f_os ** 2) * 2.0 * var_os ** 2 / max(n_os - 1.0, 1.0)
                                 + (f_bg ** 2) * 2.0 * var_bg ** 2 / max(n_ss - 1.0, 1.0)))
        mu_s = float(lin["mu_s"])
        se_mu_s = float(lin["se_mu_s"])
        var_s = float(lin["var_s"])
        cm = np.array([[jm @ C @ jm, jm @ C @ jv], [jv @ C @ jm, jv @ C @ jv]])
        cells[str(c)] = {
            "model_mean": mean, "model_var": var, "model_nwin": float(nwin), "model_fw": base[c]["fw"],
            "model_sd_mean_stat": sd_mean_stat, "model_sd_var_stat": sd_var_stat,
            "model_sd_mean_post": sd_mean_post, "model_sd_var_post": sd_var_post,
            "gen_mean": gen[c]["mean"], "gen_var": gen[c]["var"],
            "d_mean_vs_gen_MeV": 1000.0 * (mean - gen[c]["mean"]),
            "d_var_vs_gen_percent": 100.0 * (var / gen[c]["var"] - 1.0),
            "base_mean": base[c]["mean"], "base_var": base[c]["var"],
            "data_mean": mu_s, "data_var": var_s, "data_se_mean": se_mu_s, "data_se_var": se_var_s,
            "d_mean_MeV": 1000.0 * (mean - mu_s), "d_var": var - var_s,
            "pull_mean": float((mean - mu_s) / np.sqrt(se_mu_s ** 2 + sd_mean_post ** 2 + sd_mean_stat ** 2)),
            "pull_var": float((var - var_s) / np.sqrt(se_var_s ** 2 + sd_var_post ** 2 + sd_var_stat ** 2)),
            "cov_model_mean_var": [[float(v) for v in row] for row in cm],
            "data_se_var_over_var": se_var_s / max(var_s, 1e-30),
        }
    out["cells"] = cells

    # --- the combined test on the sixteen numbers, with the model's cross-cell correlation kept
    cs = sorted(cells, key=int)
    n = len(cs)
    J = np.zeros((2 * n, 12))
    delta = np.zeros(2 * n)
    Cd = np.zeros(2 * n)
    for i, c in enumerate(cs):
        q = cells[c]
        J[i] = [der[k][int(c)]["mean"] for k in range(12)]
        J[n + i] = [der[k][int(c)]["var"] for k in range(12)]
        delta[i] = q["d_mean_MeV"] / 1000.0
        delta[n + i] = q["d_var"]
        Cd[i] = q["data_se_mean"] ** 2 + q["model_sd_mean_stat"] ** 2
        Cd[n + i] = q["data_se_var"] ** 2 + q["model_sd_var_stat"] ** 2
    Cm = J @ C @ J.T
    Ctot = np.diag(Cd) + Cm
    chi2 = float(delta @ np.linalg.solve(Ctot, delta))
    out["combined"] = {"n_cells": n, "n_numbers": 2 * n, "chi2": chi2, "ndf": 2 * n,
                       "chi2_over_ndf": chi2 / (2 * n),
                       "pulls_mean": {c: cells[c]["pull_mean"] for c in cs},
                       "pulls_var": {c: cells[c]["pull_var"] for c in cs}}
    out["predictions"] = {
        "P1_max_abs_dmean_vs_gen_MeV": max(abs(cells[c]["d_mean_vs_gen_MeV"]) for c in cs),
        "P2_max_abs_dvar_vs_gen_percent": max(abs(cells[c]["d_var_vs_gen_percent"]) for c in cs),
        "P3_max_sd_mean_post": max(cells[c]["model_sd_mean_post"] for c in cs),
        "P3_max_sd_var_post": max(cells[c]["model_sd_var_post"] for c in cs),
        "P4_min_abs_pull_mean": min(abs(cells[c]["pull_mean"]) for c in cs),
        "P5_min_data_se_var_over_var": min(cells[c]["data_se_var_over_var"] for c in cs),
    }
    json.dump(out, open(os.path.join(HERE, OUTNAME), "w", encoding="utf-8"), indent=1)
    print("combined chi2 %.2f / %d" % (chi2, 2 * n))
    for c in cs:
        q = cells[c]
        print("cell %2s  model %.4f +/- %.4f (post %.4f)  data %.4f +/- %.4f  d %.2f MeV  pull % .2f | "
              "var %.5f vs %.5f pull % .2f" % (c, q["model_mean"], q["model_sd_mean_stat"], q["model_sd_mean_post"],
                                               q["data_mean"], q["data_se_mean"], q["d_mean_MeV"], q["pull_mean"],
                                               q["model_var"], q["data_var"], q["pull_var"]))
    print("written %s, %.0f s" % (OUTNAME, time.time() - t0))


if __name__ == "__main__":
    main()
