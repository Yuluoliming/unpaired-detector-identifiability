
"""19-cell seed covariance: the 16 low-pT J/psi anchor cells plus the three
usable pT in [40, 200] GeV cells.  The fourth high-pT cell, (ieta=3, ipt=4),
has no usable anchor (summary.json stores a 0.5 MeV placeholder and the data
fit returns 1.53 MeV), so a 20x20 matrix is not available; 19x19 is the maximum.

Inputs
    results/ml/seed40_covariance.py        (imported: loader, covariance, per-cell)
    results/ml/closure_seed40_<seed>/hist_validation.json          (16 cells)
    results/ml/closure_seed40_<seed>/hist_validation_highpt.json   (3 cells)
    results/ml/analytic_jacobian.json      (J, widths, measured errors)

Run: py -3.10 code/ml/seed40_covariance_19cell.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml"))
import seed40_covariance as base  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "seed40_covariance_19cell.json"
ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SEEDS = list(range(100, 140))
N_ETA, N_PT = 4, 5
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])


def load_highpt(logr, dev, ssim):
    meta = []
    for j, seed in enumerate(SEEDS):
        p = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"closure_seed40_{seed}" / "hist_validation_highpt.json"
        h = json.loads(p.read_text(encoding="utf-8"))
        for row in h["rows"]:
            c = int(row["ieta"]) * N_PT + int(row["ipt"])
            logr[c, j] = float(np.log(row["sigma_sim_MeV"] / row["sigma_data_MeV"]))
            dev[c, j] = float(row["dev"])
            ssim[c, j] = float(row["sigma_sim_MeV"])
        for g in h["gated_out"]:
            meta.append({"seed": seed, "ieta": g["ieta"], "ipt": g["ipt"],
                         "reason": g["reason"], "sigma_data_MeV": g.get("sigma_data_MeV")})
    return meta


def fisher_19(logr, dev, rel, av):
    a = json.loads(ANALYTIC.read_text(encoding="utf-8"))
    J = np.array([c["J_analytic"] for c in a["cells"]], dtype=float)
    w = np.array([c["w_analytic_MeV"] / 1000.0 for c in a["cells"]], dtype=float)
    cells = np.array([[c["ieta"], c["ipt"]] for c in a["cells"]], dtype=int)
    err = {(int(c["ieta"]), int(c["ipt"])): float(c["err_meas_pct"]) / 100.0
           for c in a["cells"] if c.get("err_meas_pct") is not None}
    idx = {(int(x), int(y)): k for k, (x, y) in enumerate(cells)}
    rows19 = [idx[(int(c) // N_PT, int(c) % N_PT)] for c in av]
    Jr = (J @ np.diag(THETA0)) / w[:, None]
    A = Jr[rows19]
    X = logr[av]
    C = np.cov(X, ddof=1)
    sig = np.array([err[(int(c) // N_PT, int(c) % N_PT)] for c in av])
    diff = float(np.max(np.abs(sig - rel[av])))

    def proj(u_raw, Cm, s):
        nrm = float(np.linalg.norm(u_raw))
        u = u_raw / nrm
        stat = float(np.sqrt(u @ np.diag(s ** 2) @ u))
        seed = float(np.sqrt(u @ Cm @ u))
        return u, nrm, {"stat_err_pct": 100 * stat, "seed_sys_pct": 100 * seed,
                        "seed_over_stat": seed / stat}

    def dirn(rows, Cm, s):
        Ar = Jr[rows]
        F = Ar.T @ np.diag(1.0 / s ** 2) @ Ar
        ev, V = np.linalg.eigh(F)
        u, nrm, out = proj(Ar @ V[:, 0], Cm, s)
        ub, _, best = proj(Ar @ V[:, -1], Cm, s)
        marg = np.sqrt(np.diag(np.linalg.inv(F)))
        out.update({
            "n_cells": len(rows),
            "fisher_eigenvalues": [float(x) for x in ev],
            "fisher_condition": float(ev[-1] / ev[0]),
            "v_worst_theta0_units": [float(x) for x in V[:, 0]],
            "u_unit_norm": [float(x) for x in u],
            "u_raw_norm_per_theta0": nrm,
            "marginal_stat_theta0": [float(x) for x in marg],
            "marginal_stat_pct_of_theta0": [float(100 * x) for x in marg],
            "cond_Jn": float(np.linalg.cond(Ar)),
        })
        best.update({"n_cells": len(rows)})
        return out, best

    # 19-cell Fisher projected on the 19x19 seed covariance
    w19, best19 = dirn(rows19, C, sig)
    # 16-cell Fisher projected on its own 16x16 covariance (continuity baseline)
    av16 = np.array([c for c in av if c % N_PT != 4])
    rows16 = [idx[(int(c) // N_PT, int(c) % N_PT)] for c in av16]
    C16 = np.cov(logr[av16], ddof=1)
    w16, best16 = dirn(rows16, C16, sig[np.isin(av, av16)])
    # 19-cell Fisher direction, projected only through its 16 low-pT components
    # (what a 16-cell covariance can legitimately constrain)
    m16 = np.isin(av, av16)
    u19_16 = np.array(w19["u_unit_norm"])[m16]
    u19_16 = u19_16 / np.linalg.norm(u19_16)
    stat16 = float(np.sqrt(u19_16 @ np.diag(sig[m16] ** 2) @ u19_16))
    seed16 = float(np.sqrt(u19_16 @ C16 @ u19_16))
    w19_16 = {"stat_err_pct": 100 * stat16, "seed_sys_pct": 100 * seed16,
              "seed_over_stat": seed16 / stat16,
              "note": "19-cell worst direction renormalised on the 16 low-pT cells; "
                      "seed covariance is the 16x16 low-pT block"}
    return {"error_source": "analytic_jacobian.json err_meas_pct",
            "max_abs_diff_vs_anchor_rel": diff,
            "theta0": [float(x) for x in THETA0],
            "worst19": w19, "best19": best19,
            "worst16_baseline": w16, "best16_baseline": best16,
            "worst19_restricted_to_16": w19_16}


def main():
    logr, dev, sdata, ssim, _, _, _ = base.load_products()
    gated = load_highpt(logr, dev, ssim)
    rel, usable, anchor, eta_edges, pt_edges, all_rel = base.load_anchor()
    avail = np.all(np.isfinite(logr), axis=1)
    av = np.where(avail)[0]
    per_cell = base.per_cell_block(logr, dev, rel, av, SEEDS)
    X = logr[av]
    cov = base.cov_block(X, av, eta_edges)
    corr = base.corr_spectrum(X)
    fisher = fisher_19(logr, dev, rel, av)
    # pass counts with and without the high-pT cells
    npass = np.sum(dev[av] <= base.PASS_TOL, axis=0)
    npass16 = np.sum(dev[[c for c in av if c % N_PT != 4]] <= base.PASS_TOL, axis=0)
    npass_hi = np.sum(dev[[c for c in av if c % N_PT == 4]] <= base.PASS_TOL, axis=0)
    xbar = X.mean(axis=1)
    v1 = np.array(cov["top3"][0]["vector"])
    cos = float(v1 @ xbar / (np.linalg.norm(v1) * np.linalg.norm(xbar)))
    doc = {
        "meta": {
            "title": "19-cell seed covariance (16 low-pT + 3 high-pT J/psi anchor cells)",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seeds": SEEDS, "n_seeds": len(SEEDS),
            "n_cells_available": int(av.size),
            "missing_cells": [[3, 4]],
            "missing_reason": ("(3,4): summary.json flags the cell unusable and stores sigma=0.5 MeV; "
                               "the same fit_peak estimator returns 1.53 MeV, so the 10% data-vs-anchor "
                               "gate fails. 20x20 is therefore not available; 19x19 is the maximum."),
            "highpt_source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_<seed>/hist_validation_highpt.json",
            "highpt_estimator": ("identical to validate_hist.py: stored full-statistics histogram, "
                                 "Gaussian + quadratic background, 120k truth resamples, 10% gate"),
            "highpt_min_data": 5000,
            "residual_definition": "r[s,c] = ln(sigma_sim[s,c] / sigma_data[c])",
            "pass_criterion": "|1 - sigma_sim/sigma_data| <= 0.10",
        },
        "cells": [{"index": int(c), "ieta": int(c) // N_PT, "ipt": int(c) % N_PT} for c in av],
        "per_cell": per_cell,
        "covariance": cov,
        "corr_spectrum": corr,
        "common_mode": {
            "lambda1_fraction": cov["eigenvalue_fraction"][0],
            "lambda2_fraction": cov["eigenvalue_fraction"][1],
            "lambda1_over_lambda2": float(cov["eigenvalues"][0] / cov["eigenvalues"][1]),
            "participation_ratio": cov["participation_ratio"],
            "all_correlations_positive": bool(cov["corr_fraction_positive"] == 1.0),
            "cosine_eigvec1_vs_mean_residual": cos,
            "rms_seed_scatter_pct": cov["rms_log_ratio_pct"],
        },
        "highpt_seed_scatter": {
            "per_cell": [
                {"ieta": int(c) // N_PT, "ipt": int(c) % N_PT,
                 "mean_ratio": float(np.exp(np.mean(logr[c]))),
                 "std_log_pct": float(100 * np.std(logr[c], ddof=1)),
                 "min_ratio": float(np.exp(np.min(logr[c]))),
                 "max_ratio": float(np.exp(np.max(logr[c]))),
                 "pass_count": int(np.sum(dev[c] <= base.PASS_TOL))}
                for c in av if c % N_PT == 4
            ],
            "note": ("these cells are outside the training pT range (5-40 GeV); the 40 retrained "
                     "seeds scatter far more here than in the low-pT cells, so the seed mean is not "
                     "a single-model bias"),
        },
        "pass_distribution": {
            "n_cells": int(av.size),
            "per_seed_19": [int(x) for x in npass],
            "per_seed_16_lowpt": [int(x) for x in npass16],
            "per_seed_3_highpt": [int(x) for x in npass_hi],
            "mean_19": float(np.mean(npass)),
            "min_19": int(np.min(npass)), "max_19": int(np.max(npass)),
            "mean_16_lowpt": float(np.mean(npass16)),
            "mean_3_highpt": float(np.mean(npass_hi)),
            "note": "the 19-cell count is not the paper's 30/36 benchmark count; those are different cell sets",
        },
        "fisher_projection": fisher,
        "gated_out": gated[:8] + ([{"note": f"{len(gated)-8} further repeated gated rows omitted"}] if len(gated) > 8 else []),
    }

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

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(conv(doc), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"cells {av.size}, seeds {len(SEEDS)}")
    for c in av:
        if c % N_PT == 4:
            print(f"highpt {c//N_PT},4 mean_ratio {np.exp(np.mean(logr[c])):.4f} "
                  f"std {100*np.std(logr[c],ddof=1):.2f}% pass {int(np.sum(dev[c]<=base.PASS_TOL))}/40")
    print(f"pass19 mean {np.mean(npass):.2f} range {npass.min()}-{npass.max()} "
          f"(16 lowpt {np.mean(npass16):.2f}, 3 highpt {np.mean(npass_hi):.2f})")
    print(f"lambda1 {cov['eigenvalue_fraction'][0]:.4f} PR {cov['participation_ratio']:.3f} "
          f"corr positive {cov['corr_fraction_positive']:.3f} cos {cos:.3f}")
    for k in ("worst19", "worst16_baseline", "worst19_restricted_to_16"):
        f = fisher[k]
        print(f"{k}: stat {f['stat_err_pct']:.4f}% seed {f['seed_sys_pct']:.3f}% "
              f"ratio {f['seed_over_stat']:.2f} cond {f.get('cond_Jn')}")
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
