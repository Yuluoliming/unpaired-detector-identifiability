"""Seed-to-seed covariance of the J/psi closure residuals (review comment 2).

Review comment 2 asks for the closure residual distribution and a full-rank
covariance built from the 40 retrained seeds (closure_seed40_100 .. _139), with
the seed systematic error along the Fisher worst direction compared with the
anchor statistical error.

Data
    hist_validation.json, one per seed.  The J/psi region reports one row per
    (ieta, ipt) cell with sigma_data_MeV (anchor width) and sigma_sim_MeV
    (model width).  The residual used here is

        r[s, c] = ln( sigma_sim[s, c] / sigma_data[c] ),

    i.e. the log of "model width / anchor width".  sigma_data is identical for
    all 40 seeds (checked below), so the seed covariance of r equals the seed
    covariance of ln sigma_sim and the per-cell mean is the seed-independent
    model-vs-data bias.

Boundary
    hist_validation reports 16 J/psi cells (ieta 0..3 x ipt 0..3); the four
    pT in [40, 200] GeV cells (ipt = 4) have no per-seed closure record.  The
    matrix is therefore stored as 20 x 40 with four null rows, and every
    statistic is computed on the 16 x 40 block that actually exists.

Run:  python code/ml/seed40_covariance.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "seed40_covariance.json"
ANCHOR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
FISHER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"
ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "benchmark_seed_robustness.json"
FITREPORT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_report_seed40_100.json"

SEEDS = list(range(100, 140))
N_ETA = 4
N_PT = 5
N_CELL = N_ETA * N_PT
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
PNAMES = ("a0", "b", "s_eta", "s_phi")
PASS_TOL = 0.10          # hist_validation's own criterion: |1 - ratio| <= 0.10
BOOT = 2000
BOOT_SEED = 20261104


# --------------------------------------------------------------------------- io
def load_products():
    """Return the 20 x 40 residual matrix, pass counts and the anchor errors."""
    logr = np.full((N_CELL, len(SEEDS)), np.nan)
    dev = np.full((N_CELL, len(SEEDS)), np.nan)
    sdata = np.full((N_CELL, len(SEEDS)), np.nan)
    ssim = np.full((N_CELL, len(SEEDS)), np.nan)
    n_pass = np.zeros(len(SEEDS), dtype=int)
    n_pass_all = np.zeros(len(SEEDS), dtype=int)
    n_pass_file = np.zeros(len(SEEDS), dtype=int)
    for j, seed in enumerate(SEEDS):
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"closure_seed40_{seed}" / "hist_validation.json"
        h = json.loads(path.read_text(encoding="utf-8"))
        reg = h["regions"]["jpsi"]
        n_pass_file[j] = int(reg["n_pass"])
        n_pass_all[j] = int(h["overall_primary"]["n_pass"])
        for row in reg["rows"]:
            i = int(row["ieta"]) * N_PT + int(row["ipt"])
            sdata[i, j] = float(row["sigma_data_MeV"])
            ssim[i, j] = float(row["sigma_sim_MeV"])
            logr[i, j] = float(np.log(row["sigma_sim_MeV"] / row["sigma_data_MeV"]))
            dev[i, j] = float(row["dev"])
        n_pass[j] = int(np.sum(dev[:, j] <= PASS_TOL))
    return logr, dev, sdata, ssim, n_pass, n_pass_all, n_pass_file


def load_anchor():
    """Per-cell relative anchor error sigma_err/sigma, keyed by cell centre."""
    s = json.loads(ANCHOR.read_text(encoding="utf-8"))
    eta_edges = np.array(s["eta_edges"], dtype=float)
    pt_edges = np.array(s["pt_edges"], dtype=float)
    rel = np.full(N_CELL, np.nan)
    usable = np.zeros(N_CELL, dtype=bool)
    all_usable_rel = []
    for sl in s["regions"]["jpsi"]["slices"]:
        ec = 0.5 * (sl["abseta"][0] + sl["abseta"][1])
        pc = 0.5 * (sl["apt"][0] + sl["apt"][1])
        ie = int(np.searchsorted(eta_edges, ec, side="right") - 1)
        ip = int(np.searchsorted(pt_edges, pc, side="right") - 1)
        f = sl["fit"]
        rel[ie * N_PT + ip] = float(f["sigma_err"] / f["sigma"])
        usable[ie * N_PT + ip] = bool(sl["usable"])
        if sl["usable"]:
            all_usable_rel.append(float(f["sigma_err"] / f["sigma"]))
    return rel, usable, s, eta_edges, pt_edges, np.array(all_usable_rel)


# ------------------------------------------------------------------ statistics
def per_cell_block(logr, dev, rel, av, seeds):
    rows = []
    for c in range(N_CELL):
        r = logr[c, :]
        if not np.all(np.isfinite(r)):
            rows.append({
                "index": c, "ieta": c // N_PT, "ipt": c % N_PT,
                "available": False, "n_seeds": 0,
                "mean_log_ratio": None, "std_log_ratio": None,
                "sem_log_ratio": None, "mean_rel_pct": None,
                "std_pct": None, "mean_abs_dev_pct": None,
                "pass_count": None, "quoted_err_pct": None,
                "chi2_cell": None, "chi2_per_dof": None,
                "scatter_to_quoted": None,
            })
            continue
        d = dev[c, :]
        m = float(np.mean(r))
        sd = float(np.std(r, ddof=1))
        q = float(rel[c])
        chi2 = (len(r) - 1) * sd * sd / (q * q)
        rows.append({
            "index": c, "ieta": c // N_PT, "ipt": c % N_PT,
            "available": True, "n_seeds": int(len(r)),
            "mean_log_ratio": m,
            "mean_rel_pct": float(100.0 * (np.exp(m) - 1.0)),
            "std_log_ratio": sd,
            "std_pct": float(100.0 * sd),
            "sem_log_ratio": float(sd / np.sqrt(len(r))),
            "mean_abs_dev_pct": float(100.0 * np.mean(d)),
            "pass_count": int(np.sum(d <= PASS_TOL)),
            "pass_fraction": float(np.mean(d <= PASS_TOL)),
            "quoted_err_pct": float(100.0 * q),
            "chi2_cell": float(chi2),
            "chi2_per_dof": float(chi2 / (len(r) - 1)),
            "scatter_to_quoted": float(sd / q),
            "bias_over_quoted": float(abs(m) / q),
            "bias_z": float(abs(m) / (sd / np.sqrt(len(r)))),
        })
    return rows


def cov_block(X, av, eta_edges):
    """Covariance, eigen-spectrum and shape diagnostics for the 16 x n matrix."""
    p, n = X.shape
    C = np.cov(X, ddof=1)
    ev, V = np.linalg.eigh(C)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    V = V[:, order]
    tot = float(ev.sum())
    pr = float(tot * tot / np.sum(ev * ev))
    frac = ev / tot
    n95 = int(np.searchsorted(np.cumsum(frac), 0.95) + 1)
    Cc = np.corrcoef(X)
    off = Cc[~np.eye(p, dtype=bool)]
    grid = []
    for k in range(min(3, p)):
        v = V[:, k]
        g = np.zeros((N_ETA, N_PT))
        for a, c in enumerate(av):
            g[c // N_PT, c % N_PT] = v[a]
        grid.append({
            "rank": k + 1,
            "eigenvalue": float(ev[k]),
            "variance_fraction": float(frac[k]),
            "vector": [float(x) for x in v],
            "grid_eta_x_pt": [[float(x) for x in row] for row in g],
            "eta_means": [float(np.mean(g[e, :4])) for e in range(N_ETA)],
        })
    return {
        "n_cells": p, "n_seeds": n, "dof": n - 1,
        "cov": [[float(x) for x in row] for row in C],
        "eigenvalues": [float(x) for x in ev],
        "eigenvalue_fraction": [float(x) for x in frac],
        "log10_eigenvalues": [float(np.log10(x)) if x > 0 else None for x in ev],
        "participation_ratio": pr,
        "rank_95pct": n95,
        "condition_number": float(ev[0] / ev[-1]),
        "trace": tot,
        "mean_variance_per_cell": float(tot / p),
        "rms_log_ratio_pct": float(100.0 * np.sqrt(tot / p)),
        "corr": [[float(x) for x in row] for row in Cc],
        "corr_min_offdiag": float(off.min()),
        "corr_max_offdiag": float(off.max()),
        "corr_mean_offdiag": float(off.mean()),
        "corr_fraction_positive": float(np.mean(off > 0)),
        "n_pairs": int(len(off)),
        "top3": grid,
    }


def corr_spectrum(X):
    """Eigen-spectrum of the seed correlation matrix (unit diagonal)."""
    R = np.corrcoef(X)
    ev = np.linalg.eigvalsh(R)[::-1]
    tot = float(ev.sum())
    off = R[~np.eye(R.shape[0], dtype=bool)]
    return {
        "matrix": "seed correlation matrix R_ij = C_ij / sqrt(C_ii C_jj), diagonal = 1",
        "eigenvalues": [float(x) for x in ev],
        "lambda1_fraction": float(ev[0] / tot),
        "lambda2_fraction": float(ev[1] / tot),
        "lambda3_fraction": float(ev[2] / tot),
        "participation_ratio": float(tot * tot / float(np.sum(ev * ev))),
        "offdiag_mean": float(off.mean()),
        "offdiag_min": float(off.min()),
        "offdiag_max": float(off.max()),
        "fraction_positive_offdiag": float(np.mean(off > 0)),
        "n_cells": int(R.shape[0]),
    }


def load_jacobian(source):
    """Load the 20-cell Jacobian in one cell ordering for either source.

    Both sources store J[c, f] = d ln(sigma_c) / d theta_f at theta0 with cells
    ordered ieta * N_PT + ipt.  'analytic' is the closed-form G from
    results/ml/analytic_jacobian.json; 'npz' is the finite-difference product
    results/ml/fisher_jacobian.npz, kept only as a control.
    """
    if source == "analytic":
        a = json.loads(ANALYTIC.read_text(encoding="utf-8"))
        J = np.array([c["J_analytic"] for c in a["cells"]], dtype=float)
        # J_analytic is d sigma / d theta in GeV per unit theta (the generator's
        # M0 is the J/psi mass in GeV), so the width must be in GeV as well.
        w = np.array([c["w_analytic_MeV"] / 1000.0 for c in a["cells"]], dtype=float)
        cells = np.array([[c["ieta"], c["ipt"]] for c in a["cells"]], dtype=int)
        err = {(int(c["ieta"]), int(c["ipt"])): float(c["err_meas_pct"]) / 100.0
               for c in a["cells"] if c.get("err_meas_pct") is not None}
        meta = {
            "source": "analytic G",
            "path": str(ANALYTIC.relative_to(ROOT)).replace("\\", "/"),
            "json_keys": "cells[i].J_analytic, cells[i].w_analytic_MeV, cells[i].err_meas_pct",
            "definition": "J_analytic[c,f] = d sigma_c / d theta_f at theta0 (GeV per unit theta)",
            "width_column": "w_analytic_MeV / 1000 (GeV)",
            "theta0": [float(x) for x in THETA0],
        }
        return J, w, cells, meta, err
    if source == "npz":
        z = np.load(FISHER)
        J = z["J"].astype(float)
        w = z["widths"].astype(float)
        cells = z["cells"].astype(int)
        meta = {
            "source": "npz finite-difference product",
            "path": str(FISHER.relative_to(ROOT)).replace("\\", "/"),
            "json_keys": "J, widths, cells",
            "definition": "J[c,f] = d ln(sigma_c) / d theta_f at theta0 (dimensionless)",
            "width_column": "widths",
            "theta0": [float(x) for x in THETA0],
        }
        return J, w, cells, meta, None
    raise SystemExit(f"unknown jacobian source {source!r}; use analytic or npz")


def print_jacobian_head(source):
    J, w, cells, meta, _ = load_jacobian(source)
    print(f"[{source}] J shape {J.shape} cells {cells.shape} params {len(PNAMES)}")
    for k in range(2):
        print(f"[{source}] cell {tuple(int(x) for x in cells[k])} "
              f"J = {[round(float(x), 6) for x in J[k]]} w_GeV = {w[k]:.6f}")
    return J, w, cells, meta


def fisher_block(logr, dev, rel, av, sdata, jac="analytic"):
    """Worst Fisher direction projected on the seed covariance."""
    J, w0, cells, jac_meta, err_map = load_jacobian(jac)
    idx = {(int(a), int(b)): k for k, (a, b) in enumerate(cells)}
    rows20 = [idx[(c // N_PT, c % N_PT)] for c in range(N_CELL)]
    rows16 = [idx[(c // N_PT, c % N_PT)] for c in av]

    Jr = (J @ np.diag(THETA0)) / w0[:, None]      # relative width per theta0 unit
    sig = rel.copy()
    err_diff = None
    if err_map is not None:
        sig_an = np.array([err_map[(int(c) // N_PT, int(c) % N_PT)] for c in av])
        err_diff = float(np.max(np.abs(sig_an - rel[av])))
        sig[av] = sig_an
    X = logr[av]
    C16 = np.cov(X, ddof=1)

    def project(u_raw, C, sigma):
        """Unit-normalise a cell-space direction and compare seed vs stat error."""
        nrm = float(np.linalg.norm(u_raw))
        u = u_raw / nrm
        stat = float(np.sqrt(u @ np.diag(sigma ** 2) @ u))
        seed = float(np.sqrt(u @ C @ u))
        return u, {
            "u_unit_norm": [float(x) for x in u],
            "u_raw_norm_per_theta0": nrm,
            "stat_err_pct": 100.0 * stat,
            "seed_sys_pct": 100.0 * seed,
            "seed_over_stat": seed / stat if stat > 0 else None,
        }

    def direction(rows, C, sigma, sub=None):
        """Fisher worst direction on 'rows'; project with covariance C.

        sub: indices into 'rows' that the covariance C covers (used for the
        20-cell Fisher, whose direction is truncated to the 16 measured cells).
        """
        Jrr = Jr[rows]
        F = Jrr.T @ np.diag(1.0 / sigma ** 2) @ Jrr
        ev, V = np.linalg.eigh(F)
        v = V[:, 0]
        u_raw = Jrr @ v
        if sub is not None:
            u_raw = u_raw[sub]
            sigma = sigma[sub]
        u, out = project(u_raw, C, sigma)
        out.update({
            "fisher_eigenvalues": [float(x) for x in ev],
            "fisher_condition": float(ev[-1] / ev[0]),
            "v_worst_theta0_units": [float(x) for x in v],
            "u_unit_norm": [float(x) for x in u],
        })
        return out

    worst16 = direction(rows16, C16, sig[av])
    # best-constrained direction for contrast
    Jrr = Jr[rows16]
    F = Jrr.T @ np.diag(1.0 / sig[av] ** 2) @ Jrr
    ev, V = np.linalg.eigh(F)
    u_best, best16 = project(Jrr @ V[:, -1], C16, sig[av])

    # full 20-cell Fisher (what the 20-cell analysis would call worst), truncated
    sub16 = [rows20.index(r) for r in rows16]
    worst20 = direction(rows20, C16, sig, sub=sub16)
    # 12 training cells (ipt 1..3) only
    tr = [k for k, c in enumerate(av) if (c % N_PT) != 0]
    tr_rows = [rows16[k] for k in tr]
    C12 = np.cov(X[tr], ddof=1)
    worst12 = direction(tr_rows, C12, sig[av][tr])

    # equivalent parameter jitter: least squares of the seed deviations on Jr
    Xd = X - X.mean(axis=1, keepdims=True)
    F16 = Jrr.T @ np.diag(1.0 / sig[av] ** 2) @ Jrr
    jitter, *_ = np.linalg.lstsq(Jrr, Xd, rcond=None)
    jit = np.std(jitter, axis=1, ddof=1)
    marg = np.sqrt(np.diag(np.linalg.inv(F16)))
    # how much of the seed variance lives in the 4-dim response subspace
    B = Jrr
    Q = B @ np.linalg.inv(B.T @ B) @ B.T
    var_in_sub = float(np.trace(Q @ C16 @ Q) / np.trace(C16))
    xbar16 = X.mean(axis=1)
    bias_in_sub = float(np.linalg.norm(Q @ xbar16) ** 2 / np.linalg.norm(xbar16) ** 2)

    # condition numbers of the normalised Jacobian (all entries dimensionless)
    Jn = Jrr
    cond_Jn = float(np.linalg.cond(Jn))
    evF = np.linalg.eigvalsh(F16)
    cond_F = float(evF[-1] / evF[0])
    cond_JnCinvhalf = float(np.sqrt(cond_F))

    # subspace null test: how much seed variance a k=4 subspace absorbs by chance
    def absorb(Qm):
        return float(np.trace(Qm @ C16 @ Qm) / np.trace(C16))

    a0col = Jrr[:, :1]
    Qa0 = a0col @ np.linalg.inv(a0col.T @ a0col) @ a0col.T
    frac_a0 = absorb(Qa0)
    rng = np.random.default_rng(BOOT_SEED)
    null = []
    for _ in range(1000):
        G = rng.standard_normal((av.size, 4))
        Qb, _ = np.linalg.qr(G)
        null.append(absorb(Qb @ Qb.T))
    null = np.array(null)
    subspace_null = {
        "definition": "tr(Q C Q)/tr(C) with Q the projector onto the tested subspace and C the 16x16 seed covariance",
        "space_dimension": int(av.size),
        "tested_subspace_dimension": 4,
        "a0_column_only_fraction": frac_a0,
        "response_subspace_fraction": var_in_sub,
        "random_4d_fraction_median": float(np.median(null)),
        "random_4d_fraction_p95": float(np.percentile(null, 95)),
        "n_random_subspaces": 1000,
        "rng_seed": BOOT_SEED,
    }

    return {
        "jacobian": jac_meta["path"],
        "jacobian_source": jac_meta,
        "error_model": {
            "name": "measured per-cell sigma_err/sigma",
            "source": ("analytic_jacobian.json cells[i].err_meas_pct" if err_map is not None
                       else "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json err/sigma"),
            "max_abs_diff_vs_anchor_rel": err_diff,
        },
        "condition_numbers": {
            "definition_cond_Jn": "2-norm condition number of the 16x4 normalised Jacobian Jn[c,f] = J[c,f] theta0_f / w_c",
            "definition_cond_fisher": "eigenvalue ratio lambda_max/lambda_min of F = Jn^T C^-1 Jn (C = diag(sigma^2))",
            "definition_cond_JnCinvhalf": "2-norm condition number of C^-1/2 Jn, equal to sqrt(cond_fisher)",
            "cond_Jn": cond_Jn,
            "cond_fisher": cond_F,
            "cond_JnCinvhalf": cond_JnCinvhalf,
        },
        "subspace_null": subspace_null,
        "variance_fraction_in_response_subspace": var_in_sub,
        "bias_fraction_in_response_subspace": bias_in_sub,
        "theta0": [float(x) for x in THETA0],
        "param_names": list(PNAMES),
        "worst16": worst16,
        "best16": best16,
        "worst20_truncated_to_16": worst20,
        "worst12_training_cells": worst12,
        "equivalent_param_jitter_theta0": [float(x) for x in jit],
        "equivalent_param_jitter_pct_of_theta0": [float(100.0 * x) for x in jit],
        "fisher_marginal_stat_theta0": [float(x) for x in marg],
        "jitter_over_stat": [float(a / b) for a, b in zip(jit, marg)],
    }


def stability_block(X, n_pass, av, seeds):
    n = X.shape[1]
    half = n // 2
    A, B = X[:, :half], X[:, half:]
    mA, mB = A.mean(axis=1), B.mean(axis=1)
    sA, sB = A.std(axis=1, ddof=1), B.std(axis=1, ddof=1)
    semA, semB = sA / np.sqrt(half), sB / np.sqrt(half)
    z = (mA - mB) / np.sqrt(semA ** 2 + semB ** 2)

    def half_cov(H):
        C = np.cov(H, ddof=1)
        ev = np.linalg.eigvalsh(C)[::-1]
        return {
            "eigenvalues": [float(x) for x in ev],
            "lambda1_fraction": float(ev[0] / ev.sum()),
            "participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
        }

    rng = np.random.default_rng(BOOT_SEED)
    l1f, prs, tr = [], [], []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        C = np.cov(X[:, idx], ddof=1)
        ev = np.linalg.eigvalsh(C)[::-1]
        l1f.append(ev[0] / ev.sum())
        prs.append(ev.sum() ** 2 / np.sum(ev ** 2))
        tr.append(ev.sum())
    l1f, prs, tr = map(np.array, (l1f, prs, tr))

    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    hA, hB = half_cov(A), half_cov(B)
    return {
        "half_seeds": [seeds[0], seeds[half - 1], seeds[half], seeds[-1]],
        "half_lambda1_fraction": [hA["lambda1_fraction"], hB["lambda1_fraction"]],
        "half_participation_ratio": [hA["participation_ratio"], hB["participation_ratio"]],
        "half_cov_full": [hA, hB],
        "half_mean_correlation": float(np.corrcoef(mA, mB)[0, 1]),
        "half_mean_max_abs_z": float(np.max(np.abs(z))),
        "half_mean_rms_z": float(np.sqrt(np.mean(z ** 2))),
        "half_mean_diff_pct": [float(100.0 * (a - b)) for a, b in zip(mA, mB)],
        "bootstrap_lambda1_fraction_ci95": ci(l1f),
        "bootstrap_participation_ratio_ci95": ci(prs),
        "bootstrap_trace_ci95": ci(tr),
        "bootstrap_n": BOOT,
        "bootstrap_seed": BOOT_SEED,
        "pass_count_half_means": [float(np.mean(n_pass[:half])),
                                  float(np.mean(n_pass[half:]))],
    }


# ----------------------------------------------------------------------- write
def jdump(obj, path):
    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return conv(x.tolist())
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if np.isfinite(v) else None
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jacobian", choices=("analytic", "npz"), default="analytic",
                    help="primary Jacobian source written to fisher_projection "
                         "(both are always computed and stored)")
    args = ap.parse_args()
    logr, dev, sdata, ssim, n_pass, n_pass_all, n_pass_file = load_products()
    rel, usable, anchor, eta_edges, pt_edges, all_rel = load_anchor()
    flat_q = float(np.median(all_rel))     # the paper-quoted per-cell error

    avail = np.all(np.isfinite(logr), axis=1)
    av = np.where(avail)[0]
    missing = [int(c) for c in np.where(~avail)[0]]

    # sigma_data must not depend on the seed
    spread = float(np.nanmax(np.nanmax(sdata[av], axis=1) - np.nanmin(sdata[av], axis=1)))
    sd_ident = spread < 1e-9 * float(np.nanmax(sdata[av]))

    per_cell = per_cell_block(logr, dev, rel, av, SEEDS)
    X = logr[av]                                     # 16 x 40
    cov = cov_block(X, av, eta_edges)

    # common mode: cosine between the leading seed eigenvector and the bias
    xbar = X.mean(axis=1)
    v1 = np.array(cov["top3"][0]["vector"])
    cos_v1_bias = float(v1 @ xbar / (np.linalg.norm(v1) * np.linalg.norm(xbar)))

    per_cell_pass = [int(round(pc["pass_count"])) if pc["available"] else None
                     for pc in per_cell]
    flip = [c for c in av if 0 < per_cell[c]["pass_count"] < len(SEEDS)]
    stable_pass = [int(c) for c in av if per_cell[c]["pass_count"] == len(SEEDS)]
    stable_fail = [int(c) for c in av if per_cell[c]["pass_count"] == 0]

    pass_counts = [int(x) for x in n_pass]
    hist = {}
    for v in pass_counts:
        hist[str(int(v))] = hist.get(str(int(v)), 0) + 1

    std_pct = np.array([per_cell[c]["std_pct"] for c in av])
    chi2_pd = np.array([per_cell[c]["chi2_per_dof"] for c in av])
    bias_z = np.array([per_cell[c]["bias_z"] for c in av])
    passf = np.array([per_cell[c]["pass_fraction"] for c in av])
    bias_abs = np.array([abs(per_cell[c]["mean_rel_pct"]) for c in av])
    cell_summary = {
        "std_pct_median": float(np.median(std_pct)),
        "std_pct_min": float(std_pct.min()),
        "std_pct_max": float(std_pct.max()),
        "chi2_per_dof_median": float(np.median(chi2_pd)),
        "chi2_per_dof_min": float(chi2_pd.min()),
        "chi2_per_dof_max": float(chi2_pd.max()),
        "bias_abs_pct_median": float(np.median(bias_abs)),
        "bias_z_min": float(bias_z.min()),
        "bias_z_max": float(bias_z.max()),
        "pass_fraction_median": float(np.median(passf)),
        "pass_fraction_min": float(passf.min()),
        "pass_fraction_max": float(passf.max()),
    }

    print_jacobian_head("analytic")
    print_jacobian_head("npz")
    fisher_a = fisher_block(logr, dev, rel, av, sdata, jac="analytic")
    fisher_n = fisher_block(logr, dev, rel, av, sdata, jac="npz")
    fisher = fisher_a if args.jacobian == "analytic" else fisher_n
    corr = corr_spectrum(X)
    stab = stability_block(X, n_pass.astype(float), av, SEEDS)

    # 12 training cells vs 4 held-out (ipt = 0) cells
    tr = [k for k, c in enumerate(av) if c % N_PT != 0]
    ho = [k for k, c in enumerate(av) if c % N_PT == 0]
    rms_tr = float(100.0 * np.sqrt(np.mean(np.var(X[tr], axis=1, ddof=1))))
    rms_ho = float(100.0 * np.sqrt(np.mean(np.var(X[ho], axis=1, ddof=1))))

    # independent cross-check
    bench = {}
    if BENCH.exists():
        b = json.loads(BENCH.read_text(encoding="utf-8"))
        bench = {
            "path": str(BENCH.relative_to(ROOT)).replace("\\", "/"),
            "arms": {k: {"n_oos": v.get("n_oos"), "pass": v.get("pass"),
                         "median_abs_log": v.get("median_abs_log"),
                         "mean_log_sq": v.get("mean_log_sq")}
                     for k, v in b.get("arms", {}).items()},
            "family_pass": (b.get("family") or {}).get("pass"),
            "family_n": (b.get("family") or {}).get("n"),
            "seed_spread_mean_log_sq": b.get("seed_spread_mean_log_sq"),
        }

    summ40 = {}
    SUM40 = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "seed40_closure_summary.json"
    if SUM40.exists():
        s40 = json.loads(SUM40.read_text(encoding="utf-8"))
        ref = [int(r["pass"]) for r in s40.get("rows", [])]
        summ40 = {
            "path": str(SUM40.relative_to(ROOT)).replace("\\", "/"),
            "n_seeds": s40.get("n_seeds"),
            "pass_range": [int(min(ref)), int(max(ref))],
            "pass_mean": float(np.mean(ref)),
            "our_overall_pass_matches": bool(ref == [int(x) for x in n_pass_all]),
        }

    fit = {}
    if FITREPORT.exists():
        f = json.loads(FITREPORT.read_text(encoding="utf-8"))
        fit = {"path": str(FITREPORT.relative_to(ROOT)).replace("\\", "/"),
               "bins_used": f.get("bins_used"),
               "cells": [[int(b["ieta"]), int(b["ipt"])] for b in f.get("per_bin", [])]}

    doc = {
        "meta": {
            "title": "40-seed closure residual distribution and full-rank covariance",
            "review_item": "comment 2 of the referee report",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seeds": SEEDS,
            "n_seeds": len(SEEDS),
            "n_cells_declared": N_CELL,
            "n_cells_available": int(av.size),
            "missing_cells": missing,
            "missing_reason": ("hist_validation reports 16 J/psi cells only (ipt 0..3); "
                               "the four pT in [40,200] GeV cells have no per-seed "
                               "closure record (the model is trained on pT 5-40 GeV)"),
            "dof": len(SEEDS) - 1,
            "residual_definition": "r[s,c] = ln(sigma_sim[s,c] / sigma_data[c])",
            "pass_criterion": "|1 - sigma_sim/sigma_data| <= 0.10 (hist_validation's own dev)",
            "quoted_error_definition": "per-cell sigma_err/sigma from results/anchoring/summary.json",
            "quoted_error_median_all_usable_slices_pct": float(100.0 * flat_q),
            "quoted_error_median_16_cells_pct": float(100.0 * np.nanmedian(rel[av])),
            "quoted_error_flat_pct": float(100.0 * flat_q),
            "quoted_error_n_usable_slices": int(len(all_rel)),
            "sigma_data_seed_independent": bool(sd_ident),
            "sigma_data_max_seed_spread_MeV": spread,
            "anchor_cells": int(np.sum(usable)),
            "pass_recount_matches_file": bool(np.array_equal(n_pass, n_pass_file)),
        },
        "matrix": {
            "cells": [{"index": c, "ieta": c // N_PT, "ipt": c % N_PT,
                       "available": bool(avail[c])} for c in range(N_CELL)],
            "seeds": SEEDS,
            "log_ratio_20x40": [[None if not avail[c] else float(logr[c, j])
                                 for j in range(len(SEEDS))] for c in range(N_CELL)],
            "dev_20x40": [[None if not avail[c] else float(dev[c, j])
                           for j in range(len(SEEDS))] for c in range(N_CELL)],
        },
        "per_cell": per_cell,
        "per_cell_summary": cell_summary,
        "pass_distribution": {
            "per_seed_n_pass": pass_counts,
            "n_cells": int(av.size),
            "mean": float(np.mean(pass_counts)),
            "std": float(np.std(pass_counts, ddof=1)),
            "sem": float(np.std(pass_counts, ddof=1) / np.sqrt(len(pass_counts))),
            "ci95_normal": [float(np.mean(pass_counts) - 1.96 * np.std(pass_counts, ddof=1) / np.sqrt(len(pass_counts))),
                            float(np.mean(pass_counts) + 1.96 * np.std(pass_counts, ddof=1) / np.sqrt(len(pass_counts)))],
            "ci95_percentile": [float(np.percentile(pass_counts, 2.5)),
                                float(np.percentile(pass_counts, 97.5))],
            "min": int(np.min(pass_counts)),
            "max": int(np.max(pass_counts)),
            "histogram": hist,
            "mean_fraction": float(np.mean(pass_counts) / av.size),
            "overall_primary_n_pass": [int(x) for x in n_pass_all],
            "overall_primary_mean": float(np.mean(n_pass_all)),
            "per_cell_pass_count": per_cell_pass,
            "cells_flip": flip,
            "n_cells_flip": len(flip),
            "cells_stable_pass": stable_pass,
            "cells_stable_fail": stable_fail,
        },
        "chi2": {
            "definition": "chi2_cell = 39 * var(log r_c) / quoted_err_c^2; chi2/dof = chi2_cell/39",
            "per_cell": [{"index": c, "chi2_per_dof": per_cell[c]["chi2_per_dof"],
                          "scatter_to_quoted": per_cell[c]["scatter_to_quoted"]}
                         for c in av],
            "pooled_chi2_per_dof": float(
                sum(per_cell[c]["chi2_cell"] for c in av) / (len(av) * (len(SEEDS) - 1))),
            "median_scatter_to_quoted": float(np.median([per_cell[c]["scatter_to_quoted"] for c in av])),
            "flat_quoted": {
                "quoted_pct": float(100.0 * flat_q),
                "per_cell_chi2_per_dof": [float(np.var(X[k], ddof=1) / flat_q ** 2)
                                          for k in range(len(av))],
                "pooled": float(np.mean([np.var(X[k], ddof=1) / flat_q ** 2
                                         for k in range(len(av))])),
            },
        },
        "covariance": cov,
        "corr_spectrum": corr,
        "fisher_projection": fisher,
        "fisher_projection_note": ("alias of fisher_analytic (default) or fisher_npz "
                                   "when --jacobian npz is passed; both keys are always written"),
        "fisher_analytic": fisher_a,
        "fisher_npz": fisher_n,
        "subspace_null": fisher_a["subspace_null"],
        "common_mode": {
            "lambda1_fraction": cov["eigenvalue_fraction"][0],
            "lambda2_fraction": cov["eigenvalue_fraction"][1],
            "lambda1_over_lambda2": float(cov["eigenvalues"][0] / cov["eigenvalues"][1]),
            "participation_ratio": cov["participation_ratio"],
            "all_correlations_positive": bool(cov["corr_fraction_positive"] == 1.0),
            "cosine_eigvec1_vs_mean_residual": cos_v1_bias,
            "rms_seed_scatter_pct": cov["rms_log_ratio_pct"],
            "rms_12_training_cells_pct": rms_tr,
            "rms_4_heldout_cells_pct": rms_ho,
            "mean_bias_rms_pct": float(100.0 * np.sqrt(np.mean(xbar ** 2))),
        },
        "stability": stab,
        "cross_check_benchmark": bench,
        "cross_check_seed40_summary": summ40,
        "training_cells": fit,
    }
    jdump(doc, OUT)

    # ---- stdout summary
    print(f"cells available {av.size}/{N_CELL}, dof {len(SEEDS)-1}")
    print(f"sigma_data seed independent: {sd_ident} (spread {spread:.3e} MeV)")
    print(f"pass recount == file: {np.array_equal(n_pass, n_pass_file)}")
    print(f"pass/seed mean {np.mean(pass_counts):.2f}/{av.size} "
          f"({100*np.mean(pass_counts)/av.size:.1f}%) range {min(pass_counts)}-{max(pass_counts)}")
    print(f"quoted err median (19 slices) {100*flat_q:.3f}%  (16 cells {100*np.nanmedian(rel[av]):.3f}%)  "
          f"scatter/median-quoted {np.median([per_cell[c]['scatter_to_quoted'] for c in av]):.1f}")
    print(f"pooled chi2/dof {doc['chi2']['pooled_chi2_per_dof']:.1f} "
          f"(flat 0.353%: {doc['chi2']['flat_quoted']['pooled']:.1f})")
    print(f"cell summary: std% median {cell_summary['std_pct_median']:.2f} "
          f"chi2/dof median {cell_summary['chi2_per_dof_median']:.1f} "
          f"bias% median {cell_summary['bias_abs_pct_median']:.2f}")
    print(f"lambda1 frac {cov['eigenvalue_fraction'][0]:.3f}  PR {cov['participation_ratio']:.2f}  "
          f"corr mean {cov['corr_mean_offdiag']:.2f} min {cov['corr_min_offdiag']:.2f}")
    print(f"cos(v1, bias) {cos_v1_bias:.3f}")
    for lbl, fb in ((("analytic", fisher_a), ("npz", fisher_n)) if args.jacobian == "analytic"
                    else (("npz", fisher_n), ("analytic", fisher_a))):
        cn = fb["condition_numbers"]
        print(f"[{lbl}] worst16: stat {fb['worst16']['stat_err_pct']:.4f}%  "
              f"seed {fb['worst16']['seed_sys_pct']:.3f}%  ratio {fb['worst16']['seed_over_stat']:.1f}  "
              f"cond_Jn {cn['cond_Jn']:.1f}  cond_JnCinvhalf {cn['cond_JnCinvhalf']:.1f}")
        print(f"[{lbl}] subspace: a0-only {fb['subspace_null']['a0_column_only_fraction']:.3f}  "
              f"response {fb['subspace_null']['response_subspace_fraction']:.3f}  "
              f"random4d median {fb['subspace_null']['random_4d_fraction_median']:.3f} "
              f"p95 {fb['subspace_null']['random_4d_fraction_p95']:.3f}")
    print(f"corr spectrum: lambda1 {corr['lambda1_fraction']:.4f}  PR {corr['participation_ratio']:.2f}")
    print(f"best16 : stat {fisher['best16']['stat_err_pct']:.3f}%  "
          f"seed {fisher['best16']['seed_sys_pct']:.3f}%  ratio {fisher['best16']['seed_over_stat']:.2f}")
    print(f"worst20trunc ratio {fisher['worst20_truncated_to_16']['seed_over_stat']:.1f}  "
          f"worst12 ratio {fisher['worst12_training_cells']['seed_over_stat']:.1f}")
    print(f"half mean corr {stab['half_mean_correlation']:.3f}  max|z| {stab['half_mean_max_abs_z']:.2f}")
    print(f"flip cells {len(flip)}/{av.size}  stable pass {len(stable_pass)}  stable fail {len(stable_fail)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
