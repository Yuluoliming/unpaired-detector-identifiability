"""Scaling of the worst-direction uncertainty with the number of anchor cells (S4).

Uses the analytic Jacobian and the measured per-cell errors on the 19 usable
conditional mass spectra, and enumerates every subset.  The npz curve is kept
only as a dashed reference: its azimuthal Jacobian column is not a valid
per-event derivative (see docs/AUDIT_THIRD_ROUND).
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib.pyplot as plt  # noqa: E402
from plots.style import C, apply_style, savefig  # noqa: E402

ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SELECTION = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "selection_recheck.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fig_anchor_scaling_analytic.json"
BATCH = 65536


def relpath(path):
    """Repo-relative POSIX path, or absolute path when outside the repo root."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def enumerate_subsets(jac, width, rel):
    """Return sigma_worst / floor for every subset of at least four cells."""
    a = np.array([np.outer(j / w / r, j / w / r)
                  for j, w, r in zip(jac, width, rel)], dtype=float)
    n = len(a)
    size = 1 << n
    f = np.zeros((size, 4, 4), dtype=np.float64)
    for mask in range(1, size):
        low = mask & -mask
        f[mask] = f[mask ^ low] + a[low.bit_length() - 1]
    popcount = np.array([bin(i).count("1") for i in range(size)], dtype=np.uint8)
    eigmin = np.empty(size, dtype=np.float64)
    for start in range(0, size, BATCH):
        ev = np.linalg.eigvalsh(f[start:start + BATCH])
        eigmin[start:start + BATCH] = ev[:, 0]
    sigma = np.full(size, np.nan, dtype=np.float64)
    keep = popcount >= 4
    sigma[keep] = 1.0 / np.sqrt(eigmin[keep])
    return sigma, popcount, 1.0 / np.sqrt(eigmin[-1])


def main() -> int:
    apply_style()
    d = json.loads(ANALYTIC.read_text(encoding="utf-8"))
    cells = [c for c in d["cells"] if c.get("usable")]
    jac = np.array([c["J_analytic"] for c in cells], dtype=float)
    width = np.array([c["w_analytic_MeV"] for c in cells], dtype=float) / 1000.0
    rel = np.array([c["err_meas_pct"] for c in cells], dtype=float) / 100.0
    sigma, popcount, floor = enumerate_subsets(jac, width, rel)

    curve = {}
    for k in range(4, len(cells) + 1):
        values = sigma[popcount == k] / floor
        values = values[np.isfinite(values)]
        curve[str(k)] = {
            "n_subsets": int(values.size),
            "expected_n_subsets": math.comb(len(cells), k),
            "best_over_floor": float(values.min()),
            "median_over_floor": float(np.median(values)),
            "p05_over_floor": float(np.percentile(values, 5)),
            "p95_over_floor": float(np.percentile(values, 95)),
            "worst_over_floor": float(values.max()),
        }

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    npz_floor = float(selection["npz_saturation"]["floor"])
    npz_curve = {}
    for key, row in selection["npz_curve"].items():
        npz_curve[key] = {
            "n_draws": int(row["n_draws"]),
            "best_over_floor": float(row["sigma_best"] / npz_floor),
            "median_over_floor": float(row["sigma_median"] / npz_floor),
        }

    def first_at_or_below(curve_map, threshold):
        for key in sorted(curve_map, key=int):
            if curve_map[key]["median_over_floor"] <= threshold:
                return int(key)
        return None

    cross = {}
    exhaustive = selection["configs"]["analytic_theta0"]["exhaustive"]
    for k in ("4", "5"):
        row = exhaustive[k]
        cross[k] = {
            "selection_recheck_best": float(row["best"] / selection["configs"]["analytic_theta0"]["floor_all"]),
            "computed_best": curve[k]["best_over_floor"],
            "best_rel_diff": abs(curve[k]["best_over_floor"] - row["best"] / selection["configs"]["analytic_theta0"]["floor_all"])
                            / (row["best"] / selection["configs"]["analytic_theta0"]["floor_all"]),
            "selection_recheck_median": float(row["median"] / selection["configs"]["analytic_theta0"]["floor_all"]),
            "computed_median": curve[k]["median_over_floor"],
            "median_rel_diff": abs(curve[k]["median_over_floor"] - row["median"] / selection["configs"]["analytic_theta0"]["floor_all"])
                              / (row["median"] / selection["configs"]["analytic_theta0"]["floor_all"]),
        }

    payload = {
        "schema_version": 1,
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_anchor_scaling_analytic.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "analytic_jacobian": relpath(ANALYTIC),
            "selection_recheck": relpath(SELECTION),
        },
        "selection": {
            "n_usable": len(cells),
            "n_subsets_total_k_ge_4": int(np.sum(popcount >= 4)),
            "error_model": "measured per-cell errors (err_meas_pct)",
            "metric": "sigma_worst(S) = 1/sqrt(lambda_min(F_S)); F_S = sum_c J_c J_c^T / (rel_c w_c)^2",
        },
        "floor_abs": float(floor),
        "npz_floor_abs": npz_floor,
        "curve": curve,
        "npz_curve_reference": npz_curve,
        "k4": {
            "best_over_floor": curve["4"]["best_over_floor"],
            "median_over_floor": curve["4"]["median_over_floor"],
        },
        "median_reaches_1p4_at_k": first_at_or_below(curve, 1.4),
        "npz_median_reaches_1p4_at_k": first_at_or_below(npz_curve, 1.4),
        "cross_check": cross,
        "caption_values": {
            "k4_best_over_floor": curve["4"]["best_over_floor"],
            "k4_median_over_floor": curve["4"]["median_over_floor"],
            "median_reaches_1p4_at_k": first_at_or_below(curve, 1.4),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    k = np.arange(4, len(cells) + 1)
    best = np.array([curve[str(int(i))]["best_over_floor"] for i in k])
    med = np.array([curve[str(int(i))]["median_over_floor"] for i in k])
    npz_med = np.array([npz_curve[str(int(i))]["median_over_floor"] for i in k])

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(k, npz_med, "--", color=C["bg"], lw=1.4,
            label="finite-difference J (withdrawn): median (400 random subsets)")
    ax.plot(k, med, "o-", color=C["model"], ms=4.5, lw=1.6,
            label="analytic J: median (all subsets)")
    ax.plot(k, best, "s--", color=C["model_alt"], ms=4.0, lw=1.2,
            label="analytic J: best subset")
    ax.axhline(1.0, color="k", ls=":", lw=1.1, label="full-set floor")
    ax.axhline(1.4, color=C["bg"], ls=":", lw=0.8, alpha=0.7)
    ax.axvline(12, color=C["bg"], ls=":", lw=0.9, alpha=0.7)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 90.0)
    ax.set_xlim(3.6, 19.4)
    ax.set_xticks(np.arange(4, len(cells) + 1, 2))
    ax.set_xlabel("number of anchor cells used")
    ax.set_ylabel(r"worst-direction $1\sigma$ / full-set floor")
    ax.set_title("Where the anchor cells are matters more than how many", fontsize=9)
    ax.annotate("median four: 50.6$\\times$", xy=(4, med[0]), xytext=(4.6, 64),
                fontsize=8, color=C["muted"],
                arrowprops=dict(arrowstyle="-", lw=0.7, color=C["muted"]))
    ax.annotate("best four: 1.13$\\times$", xy=(4, best[0]), xytext=(4.6, 1.55),
                fontsize=8, color=C["muted"],
                arrowprops=dict(arrowstyle="-", lw=0.7, color=C["muted"]))
    idx12 = int(np.where(k == 12)[0][0])
    ax.annotate("12 cells: median 1.32$\\times$", xy=(12, med[idx12]),
                xytext=(12.4, 2.6), fontsize=8, color=C["muted"],
                arrowprops=dict(arrowstyle="-", lw=0.7, color=C["muted"]))
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.95)

    fig.tight_layout()
    paths = savefig(fig, "anchor_scaling", subdir="paper")
    print("wrote", ", ".join(str(p) for p in paths))
    print(f"  floor={floor:.6e}  k4 best={best[0]:.4f}  median={med[0]:.4f}")
    print(f"  median reaches 1.4 at k={first_at_or_below(curve, 1.4)}")
    print(f"  npz median reaches 1.4 at k={first_at_or_below(npz_curve, 1.4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
