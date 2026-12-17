"""Anchor-fit error validation and background-order systematics.

Steps
  1. event-level (multinomial) bootstrap of six anchor cells, 200 resamples,
     refit with measure_anchor.fit_slice; compare bootstrap sigma spread with
     the fit's sigma_err;
  2. the same six cells fitted with Poisson-like weights sqrt(max(counts,1));
  3. per-cell background-order systematics from the three stored polynomial
     orders (linear, quadratic, cubic) for every usable J/psi cell;
  4. propagate the background-order term (and the bootstrap multiplier, when
     the bootstrap spread is systematically larger) into the four-parameter
     Fisher marginals, the best-four-floor ratio and the median-four ratio at
     theta0.

Writes
  results/ml/anchor_bootstrap.json
  results/ml/anchor_bkg_order_syst.json
  results/ml/fisher_error_sensitivity.json

Run: py -3.10 code/ml/anchor_error_systematics.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES, REGIONS, fit_slice  # noqa: E402
from ml.selection_recheck import exhaust, sigma_worst  # noqa: E402

HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
BKG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_background_order.json"
AN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
OUT_BOOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_bootstrap.json"
OUT_BKG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_bkg_order_syst.json"
OUT_SENS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_error_sensitivity.json"

CELLS = ((0, 1), (0, 2), (3, 1), (3, 3), (0, 4), (2, 4))
N_BOOT = 200
SEED = 20261106


def slice_map():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for row in s["regions"]["jpsi"]["slices"]:
        eta0 = float(row["abseta"][0])
        pt0 = float(row["apt"][0])
        ie = int(np.argmin(np.abs(np.asarray(ETA_EDGES) - eta0)))
        ip = int(np.argmin(np.abs(np.asarray(PT_EDGES) - pt0)))
        out[(ie, ip)] = row
    return out


def weighted_fit(counts, centers, spec):
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(np.float64)
    if y.sum() < 500:
        return None
    x0 = float(np.mean(x))
    f = REGIONS["jpsi"].get("model")
    # measure_anchor.fit_slice builds the same Gaussian+quadratic model privately.
    from measure_anchor import gauss_model
    f = gauss_model(x0, "gauss")
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[np.argmax(y)]), width_guess, base, 0.0, 0.0]
    bnd = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
           [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(
            f, x, y, p0=p0, bounds=bnd, maxfev=200000,
            sigma=np.sqrt(np.maximum(y, 1.0)), absolute_sigma=False)
    except Exception:  # noqa: BLE001
        return None
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    return {"sigma": float(popt[2]), "sigma_err": float(perr[2]),
            "mu": float(popt[1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    spec = REGIONS["jpsi"]
    edges = np.asarray(spec["m_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.load(HISTS)["h_jpsi"]
    sm = slice_map()
    rng = np.random.default_rng(SEED)

    boot_rows = []
    for (ie, ip) in CELLS:
        counts = hist[:, ie, ip].astype(np.int64)
        n = int(counts.sum())
        ref = sm[(ie, ip)]["fit"]
        if not sm[(ie, ip)]["usable"]:
            raise RuntimeError(f"cell {(ie, ip)} is not usable")
        draws = []
        fails = 0
        for _ in range(args.n_boot):
            y = rng.multinomial(n, counts / n)
            r = fit_slice(y, centers, spec)
            f = r.get("fit")
            if f is None:
                fails += 1
                continue
            draws.append(float(f["sigma"]))
        draws = np.asarray(draws)
        boot_std = float(draws.std(ddof=1))
        w = weighted_fit(counts, centers, spec)
        row = {
            "ieta": ie, "ipt": ip,
            "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
            "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
            "n_window": n,
            "sigma_MeV": float(ref["sigma"] * 1000.0),
            "sigma_err_MeV": float(ref["sigma_err"] * 1000.0),
            "n_boot": int(draws.size),
            "n_boot_failed": fails,
            "bootstrap_sigma_MeV": boot_std * 1000.0,
            "bootstrap_over_sigma_err": boot_std / float(ref["sigma_err"]),
            "weighted_sigma_MeV": (w["sigma"] * 1000.0) if w else None,
            "weighted_sigma_err_MeV": (w["sigma_err"] * 1000.0) if w else None,
            "weighted_over_unweighted": (w["sigma"] / float(ref["sigma"])) if w else None,
        }
        boot_rows.append(row)
        print(f"cell {(ie, ip)}: boot/sigma_err={row['bootstrap_over_sigma_err']:.3f} "
              f"weighted_delta={(row['weighted_over_unweighted'] - 1) * 100 if w else float('nan'):+.3f}%",
              flush=True)

    ratios = [r["bootstrap_over_sigma_err"] for r in boot_rows
              if r["bootstrap_over_sigma_err"] is not None]
    med_ratio = float(np.median(ratios))
    boot_doc = {
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_error_systematics.py",
            "method": "multinomial (event-level with replacement) resampling of the stored per-cell histogram counts; each draw refit with measure_anchor.fit_slice (Gaussian + quadratic background)",
            "n_boot": args.n_boot, "seed": SEED,
            "cells": [list(c) for c in CELLS],
            "note": "multinomial resampling of binned counts is the binned equivalent of resampling events with replacement; no event list is needed.",
        },
        "cells": boot_rows,
        "bootstrap_over_sigma_err_median": med_ratio,
        "bootstrap_over_sigma_err_min": float(np.min(ratios)),
        "bootstrap_over_sigma_err_max": float(np.max(ratios)),
        "bootstrap_systematically_larger": bool(med_ratio > 1.0),
        "weighted_sigma_change_pct_median": float(np.median(
            [(r["weighted_over_unweighted"] - 1) * 100 for r in boot_rows
             if r["weighted_over_unweighted"] is not None])),
    }
    OUT_BOOT.write_text(json.dumps(boot_doc, indent=1, allow_nan=False), encoding="utf-8")

    # background-order systematics per usable J/psi cell
    bkg_doc = json.loads(BKG.read_text(encoding="utf-8"))
    by_slice = {x["slice"]: x for x in bkg_doc["regions"]["jpsi"]}
    bkg_rows = []
    for (ie, ip), row in sorted(sm.items()):
        if not row.get("usable"):
            continue
        key = f"eta{ie}_pt{ip}"
        src = by_slice.get(key)
        if src is None:
            raise RuntimeError(f"background-order artifact lacks {key}")
        sig = {k: float(v) for k, v in src["sigma_MeV"].items()}
        dev = max(abs(sig[k] - sig["2"]) / sig["2"] for k in ("1", "3"))
        bkg_rows.append({
            "ieta": ie, "ipt": ip, "slice": key,
            "sigma_MeV": sig,
            "max_rel_dev_vs_quadratic": dev,
            "linear_minus_quadratic_MeV": float(src["linear_minus_quadratic_MeV"]),
            "cubic_minus_quadratic_MeV": float(src["cubic_minus_quadratic_MeV"]),
        })
    bkg_out = {
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_error_systematics.py",
            "source_fits": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_background_order.json (same Gaussian core, polynomial background order 1/2/3)",
            "definition": "max(|sigma_order - sigma_quadratic|) / sigma_quadratic over linear and cubic orders",
        },
        "cells": bkg_rows,
        "n_cells": len(bkg_rows),
        "median_rel_dev": float(np.median([r["max_rel_dev_vs_quadratic"] for r in bkg_rows])),
        "max_rel_dev": float(np.max([r["max_rel_dev_vs_quadratic"] for r in bkg_rows])),
        "max_rel_dev_cell": max(bkg_rows, key=lambda r: r["max_rel_dev_vs_quadratic"])["slice"],
    }
    OUT_BKG.write_text(json.dumps(bkg_out, indent=1, allow_nan=False), encoding="utf-8")

    # propagate into Fisher at theta0
    a = json.loads(AN.read_text(encoding="utf-8"))
    th0 = np.asarray(a["meta"]["theta0"], dtype=float)
    cells = a["cells"]
    grid = [(int(c["ieta"]), int(c["ipt"])) for c in cells]
    J = np.asarray([c["J_analytic"] for c in cells], dtype=float)
    w = np.asarray([c["w_analytic_MeV"] for c in cells], dtype=float) / 1000.0
    rel = np.asarray([c["err_meas_pct"] for c in cells], dtype=float) / 100.0
    usable = np.asarray([bool(c["usable"]) for c in cells])
    bkg_rel = np.zeros(len(cells))
    bmap = {}
    for key, src in by_slice.items():
        if key == "inclusive":
            continue
        ie, ip = key.replace("eta", "").split("_pt")
        sig = {k: float(v) for k, v in src["sigma_MeV"].items()}
        bmap[(int(ie), int(ip))] = max(
            abs(sig[k] - sig["2"]) / sig["2"] for k in ("1", "3"))
    for i, g in enumerate(grid):
        bkg_rel[i] = bmap.get(g, 0.0)
    mult = med_ratio if med_ratio > 1.0 else 1.0
    rel_eff = np.sqrt((rel * mult) ** 2 + bkg_rel ** 2)

    def marginals(rel_vec):
        A = J[usable] / (rel_vec[usable] * w[usable])[:, None]
        F = A.T @ A
        cov = np.linalg.inv(F)
        return np.sqrt(np.diag(cov)) / th0 * 100.0, float(np.linalg.cond(F))

    base_m, base_cond = marginals(rel)
    mod_m, mod_cond = marginals(rel_eff)
    base_floor = sigma_worst(J, rel, w, np.where(usable)[0])
    mod_floor = sigma_worst(J, rel_eff, w, np.where(usable)[0])
    base_ex = exhaust(J, rel, w, usable, 4, grid)
    mod_ex = exhaust(J, rel_eff, w, usable, 4, grid)

    sens = {
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_error_systematics.py",
            "reference_point": "theta0 from analytic_jacobian.meta.theta0",
            "J": "J_analytic from results/ml/analytic_jacobian.json",
            "w": "w_analytic_MeV / 1000",
            "base_error": "err_meas_pct / 100",
            "bootstrap_multiplier": mult,
            "bootstrap_multiplier_note": "median bootstrap/sigma_err over the six bootstrap cells, applied only when > 1",
            "background_term": bkg_rel.tolist(),
            "rel_eff": rel_eff.tolist(),
            "marginal_definition": "sqrt(diag(inv(F))) / theta0 * 100 with F = sum J J^T / (rel_eff w)^2",
            "floor_definition": "1/sqrt(lambda_min(F_S)) over all usable cells",
            "best4_definition": "exhaustive 3876 four-cell subsets, minimum of 1/sqrt(lambda_min(F_S))",
        },
        "marginals_base_pct": base_m.tolist(),
        "marginals_with_syst_pct": mod_m.tolist(),
        "marginal_change_factor": (mod_m / base_m).tolist(),
        "cond_F_base": base_cond,
        "cond_F_with_syst": mod_cond,
        "floor_base": base_floor,
        "floor_with_syst": mod_floor,
        "best4_base": base_ex["best"],
        "best4_with_syst": mod_ex["best"],
        "best4_over_floor_base": base_ex["best"] / base_floor,
        "best4_over_floor_with_syst": mod_ex["best"] / mod_floor,
        "best4_cells_base": base_ex["best_cells_grid"],
        "best4_cells_with_syst": mod_ex["best_cells_grid"],
        "best4_cells_changed": base_ex["best_cells"] != mod_ex["best_cells"],
        "median4_base": base_ex["median"],
        "median4_with_syst": mod_ex["median"],
        "median4_over_floor_base": base_ex["median"] / base_floor,
        "median4_over_floor_with_syst": mod_ex["median"] / mod_floor,
    }
    OUT_SENS.write_text(json.dumps(sens, indent=1, allow_nan=False), encoding="utf-8")

    print("bootstrap median ratio %.3f (min %.3f max %.3f)" %
          (med_ratio, boot_doc["bootstrap_over_sigma_err_min"],
           boot_doc["bootstrap_over_sigma_err_max"]))
    print("bkg median %.3f%% max %.3f%% (%s)" %
          (100 * bkg_out["median_rel_dev"], 100 * bkg_out["max_rel_dev"],
           bkg_out["max_rel_dev_cell"]))
    print("marginals base", np.round(base_m, 3), "with syst", np.round(mod_m, 3))
    print("best4/floor base %.4f with syst %.4f; changed=%s" %
          (sens["best4_over_floor_base"], sens["best4_over_floor_with_syst"],
           sens["best4_cells_changed"]))
    print("median4/floor base %.2f with syst %.2f" %
          (sens["median4_over_floor_base"], sens["median4_over_floor_with_syst"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
