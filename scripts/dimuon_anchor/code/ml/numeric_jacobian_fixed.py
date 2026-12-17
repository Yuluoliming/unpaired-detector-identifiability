"""Corrected numerical Jacobian: per-event angular smearing.

The original fisher_rank.py drew one scalar eta/phi shift per cell per evaluation
because rng.normal had no size argument.  This driver uses the corrected
predict_width_per_event (per-event draws), computes the central-difference
Jacobian for eight seeds, and compares it with the analytic Jacobian.

Run:  py -3.10 code/ml/numeric_jacobian_fixed.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml"))

from ml import fisher_rank as fr  # noqa: E402
from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "numeric_jacobian_fixed.json"
ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SEEDS = [5, 6, 7, 8, 9, 10, 11, 12]
THETA0 = np.asarray(fr.THETA0, dtype=np.float64)
NAMES = list(fr.NAMES)


def relative_marginal(J, w_gev, rel, theta):
    """Marginal 1-sigma parameter uncertainty in percent of theta.

    J is d(width)/d(theta) in GeV per unit theta and w_gev is the width in GeV,
    so J * theta / w is the dimensionless logarithmic derivative.
    """
    E = J * theta[None, :] / w_gev[:, None]
    F = np.zeros((theta.size, theta.size), dtype=np.float64)
    for e, r in zip(E, rel):
        F += np.outer(e, e) / (r * r)
    cov = np.linalg.pinv(F)
    return np.sqrt(np.clip(np.diag(cov), 0.0, None)) * 100.0


def main() -> int:
    t_start = time.time()
    lo, hi = fr.M0 - 0.15, fr.M0 + 0.15
    print("loading truth kinematics for the 4 x 5 anchor grid ...")
    cell_info = []
    truths = []
    for ie in range(len(ETA_EDGES) - 1):
        for ip in range(len(PT_EDGES) - 1):
            cell = (float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1]),
                    float(PT_EDGES[ip]), float(PT_EDGES[ip + 1]))
            t = fr.cell_truth(lo, hi, cell)
            if t is None:
                continue
            cell_info.append({"ieta": ie, "ipt": ip,
                              "eta_lo": cell[0], "eta_hi": cell[1],
                              "pt_lo": cell[2], "pt_hi": cell[3],
                              "n_truth": int(t["tpt"].size)})
            truths.append(t)
            print(f"  ({ie},{ip}) n={t['tpt'].size}")

    nc = len(cell_info)
    ns = len(SEEDS)
    print(f"  {nc} cells, {ns} seeds")

    w0 = np.full((ns, nc), np.nan, dtype=np.float64)
    J = np.full((ns, nc, 4), np.nan, dtype=np.float64)

    for si, seed in enumerate(SEEDS):
        t_seed = time.time()
        for ci, truth in enumerate(truths):
            w0[si, ci] = fr.predict_width_per_event(truth, THETA0, seed=seed)
            for i in range(4):
                h = max(abs(THETA0[i]) * 0.05, 1e-6)
                tp = THETA0.copy(); tp[i] += h
                tm = THETA0.copy(); tm[i] -= h
                wp = fr.predict_width_per_event(truth, tp, seed=seed)
                wm = fr.predict_width_per_event(truth, tm, seed=seed)
                J[si, ci, i] = (wp - wm) / (2.0 * h)
        print(f"  seed {seed}: {time.time() - t_seed:.1f} s")

    J12 = J[0]
    J_mean = J.mean(axis=0)
    J_std = J.std(axis=0, ddof=1)
    w_mean = np.nanmean(w0, axis=0)
    w_std = np.nanstd(w0, axis=0, ddof=1)

    ana = json.loads(ANALYTIC.read_text(encoding="utf-8"))
    ana_by_cell = {(int(c["ieta"]), int(c["ipt"])): c for c in ana["cells"]}
    cells_out = []
    ratios = []
    for ci, info in enumerate(cell_info):
        a = ana_by_cell[(info["ieta"], info["ipt"])]
        ja = np.asarray(a["J_analytic"], dtype=np.float64)
        ratio = J_mean[ci] / ja
        ratios.append(ratio)
        phi_per_seed = [float(J[k, ci, 3]) for k in range(ns)]
        cells_out.append({
            **info,
            "w0_MeV_seed5": float(w0[0, ci] * 1000.0),
            "w0_MeV_mean": float(w_mean[ci] * 1000.0),
            "w0_MeV_std": float(w_std[ci] * 1000.0),
            "J_seed5": [float(x) for x in J12[ci]],
            "J_mean": [float(x) for x in J_mean[ci]],
            "J_std": [float(x) for x in J_std[ci]],
            "J_analytic": [float(x) for x in ja],
            "ratio_mean_over_analytic": [float(x) for x in ratio],
            "phi_per_seed": phi_per_seed,
            "neg_phi_seed5": bool(J12[ci, 3] < 0),
            "neg_phi_mean": bool(J_mean[ci, 3] < 0),
            "usable": bool(a["usable"]),
            "err_meas_pct": float(a["err_meas_pct"]),
        })
    ratios = np.asarray(ratios, dtype=np.float64)

    col_summary = {}
    for i, name in enumerate(NAMES):
        r = ratios[:, i]
        col_summary[name] = {
            "median": float(np.median(r)),
            "mean": float(np.mean(r)),
            "p10": float(np.percentile(r, 10)),
            "p90": float(np.percentile(r, 90)),
            "min": float(np.min(r)),
            "max": float(np.max(r)),
            "n": int(r.size),
        }

    neg = {
        "seed5": [f"({info['ieta']},{info['ipt']})" for info in cell_info
                  if J12[cell_info.index(info), 3] < 0],
        "mean8": [f"({info['ieta']},{info['ipt']})" for info in cell_info
                  if J_mean[cell_info.index(info), 3] < 0],
        "per_seed_counts": {},
    }
    for si, seed in enumerate(SEEDS):
        neg["per_seed_counts"][str(seed)] = int(np.sum(J[si, :, 3] < 0))

    usable = [k for k, info in enumerate(cell_info) if ana_by_cell[(info["ieta"], info["ipt"])]["usable"]]
    rel = np.asarray([ana_by_cell[(cell_info[k]["ieta"], cell_info[k]["ipt"])]["err_meas_pct"] for k in usable], dtype=np.float64) / 100.0
    marg = relative_marginal(J_mean[usable], w_mean[usable], rel, THETA0)
    marg_analytic = np.asarray([0.1689451741724583, 1.6556404919814947,
                                40.086372010271724, 392.5372331996246])
    marg_ratio = marg / marg_analytic

    meta = {
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/numeric_jacobian_fixed.py",
        "theta0": [float(x) for x in THETA0],
        "names": NAMES,
        "seeds": SEEDS,
        "n_seeds": ns,
        "n_cells": nc,
        "n_usable": len(usable),
        "step_rule": "h_i = max(abs(theta0_i) * 0.05, 1e-6)",
        "difference": "central",
        "width_estimator": "soft_core_sigma(torch.float32, m0), MeV",
        "cell_order": "ieta-major (0..3), ipt-minor (0..4)",
        "runtime_s": None,
    }

    acceptance = {
        "phi_mean_negative_cells": neg["mean8"],
        "phi_mean_no_negative": len(neg["mean8"]) == 0,
        "column_ratio_median": {k: col_summary[k]["median"] for k in NAMES},
        "sigma_phi_ratio_to_analytic": float(marg_ratio[3]),
        "sigma_phi_diff_over_2x": bool(abs(marg_ratio[3] - 1.0) > 1.0),
    }

    rep = {
        "meta": meta,
        "cells": cells_out,
        "column_ratio_summary": col_summary,
        "negative_phi": neg,
        "marginal_pct": {
            "19_usable_measured_theta0": [float(x) for x in marg],
            "analytic_reference": [float(x) for x in marg_analytic],
            "ratio_to_analytic": [float(x) for x in marg_ratio],
            "n_cells": len(usable),
            "rel_source": "analytic_jacobian.json err_meas_pct / 100",
            "w_source": "8-seed mean w0 in GeV (stored w0_MeV is that value times 1000)",
        },
        "acceptance": acceptance,
    }
    meta["runtime_s"] = round(time.time() - t_start, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, allow_nan=False), encoding="utf-8")
    print("marginal_pct", [round(x, 6) for x in marg])
    print("ratio", [round(x, 4) for x in marg_ratio])
    print("neg phi mean", neg["mean8"], "seed5", neg["seed5"])
    print("wrote", OUT, "runtime", meta["runtime_s"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
