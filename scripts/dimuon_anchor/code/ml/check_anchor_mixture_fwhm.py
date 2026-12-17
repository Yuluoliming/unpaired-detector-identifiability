"""Reproduce the J/psi anchor-mixture FWHM quoted in paper/main.tex:560.

Target sentence (paper/main.tex:560-562):
    "A yield-weighted mixture of the 12 anchor Gaussians already has
     FWHM 75.4 MeV, above the model's 68.6 and the data's 60.8-64.2"

Two mixture conventions are reported because they differ by 5-8% and only one
of them is a probability density:

  density      h(m) = sum_i w_i * N(m; mu_i, sigma_i)
               with N normalised to unit area.  This is the expected mass
               distribution of the 12 cells; its FWHM is what should be
               compared with a histogram FWHM.
  peak_height  h(m) = sum_i w_i * exp(-0.5*((m-mu_i)/sigma_i)**2)
               i.e. the unit-height form used by the 2026-11-03 session code
               that produced 75.4.  It is *not* a normalised mixture: each
               cell is weighted by w_i instead of w_i/sigma_i.

Both centrings are reported: mu pinned to the PDG J/psi mass 3.0969 GeV, and
mu_i = the per-cell fitted mean.

Cell definitions (results/anchoring/summary.json, region jpsi, usable only):
    train12    the 12 cells used by the shape loss, list read from
               results/ml/fit_report_seed40_100.json:per_bin (ieta 0-3 x
               ipt 1-3, i.e. pT 5-40 GeV, all four |eta| bins)
    etaLT1p8   usable cells with abseta<1.8 and apt<40 (12 cells)
    all_usable every usable J/psi cell (19 under the 2026-11-03 summary.json)

Weights: yield_events, n_window, equal.  FWHM: 1 keV grid over M0 +/- 90 MeV,
linear interpolation at half maximum.

Cross-check (density, train12, yield): 69.95 MeV against the data's own raw
histogram in the same 12 cells, 69.68 MeV (tmp/train12_fwhm.py) - agrees to
0.4%.  The peak-height variant (75.35) misses that histogram by 8.1%.

Provenance: results/anchoring/summary.json sha256 and mtime are recorded in
the output JSON.  Writes results/ml/anchor_mixture_fwhm.json.

Run:  python code/ml/check_anchor_mixture_fwhm.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"
TRAIN_REPORT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json"
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json"

M0 = 3.0969  # PDG J/psi mass, GeV
MIN_WINDOW = 20_000  # code/ml/shape_objective.py:42
ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
WEIGHTS = ("yield_events", "n_window", "equal")
NORMS = ("density", "peak_height")


def bin_index(cell: dict) -> tuple[int, int]:
    eta_c = 0.5 * (cell["abseta"][0] + cell["abseta"][1])
    pt_c = 0.5 * (cell["apt"][0] + cell["apt"][1])
    ieta = int(np.clip(np.searchsorted(ETA_EDGES, eta_c, side="right") - 1, 0, 3))
    ipt = int(np.clip(np.searchsorted(PT_EDGES, pt_c, side="right") - 1, 0, 4))
    return ieta, ipt


def weight(cell: dict, key: str) -> float:
    if key == "equal":
        return 1.0
    if key == "yield_events":
        return float(cell["fit"]["yield_events"])
    if key == "n_window":
        return float(cell["n_window"])
    raise KeyError(key)


def mixture_fwhm(cells: list[dict], wkey: str, pinned: bool, norm: str) -> float:
    grid = np.linspace(M0 - 0.090, M0 + 0.090, 180_001)
    h = np.zeros_like(grid)
    for cell in cells:
        sigma = float(cell["fit"]["sigma"])
        mu = M0 if pinned else float(cell["fit"]["mu"])
        amp = weight(cell, wkey)
        if norm == "density":
            amp /= sigma * np.sqrt(2.0 * np.pi)
        elif norm != "peak_height":
            raise KeyError(norm)
        h += amp * np.exp(-0.5 * ((grid - mu) / sigma) ** 2)
    half = 0.5 * h.max()
    above = np.where(h >= half)[0]
    i_lo, i_hi = above[0], above[-1]
    y0, y1 = h[i_lo - 1] - half, h[i_lo] - half
    lo = grid[i_lo - 1] + (grid[i_lo] - grid[i_lo - 1]) * (-y0) / (y1 - y0)
    y0, y1 = h[i_hi] - half, h[i_hi + 1] - half
    hi = grid[i_hi] + (grid[i_hi + 1] - grid[i_hi]) * (-y0) / (y1 - y0)
    return float((hi - lo) * 1000.0)


def main() -> int:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    digest = hashlib.sha256(SUMMARY.read_bytes()).hexdigest()
    jpsi = payload["regions"]["jpsi"]["slices"]
    usable = [s for s in jpsi if s.get("usable")]
    passing = [s for s in usable if s["n_window"] >= MIN_WINDOW]

    report = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))
    train_keys = {(b["ieta"], b["ipt"]) for b in report["per_bin"]}
    train12 = [s for s in usable if bin_index(s) in train_keys]
    missing = sorted(train_keys - {bin_index(s) for s in train12})
    if missing:
        raise SystemExit(f"training bins not found among usable cells: {missing}")

    sets = {
        "train12": train12,
        "etaLT1p8": [s for s in usable if s["abseta"][1] <= 1.8 and s["apt"][0] < 40.0],
        "all_usable": usable,
    }

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "anchor-mixture FWHM, paper/main.tex:560-562; see docs/CHECK_75p4MeV_2026-11-04.md",
        "conventions": {
            "density": "sum w_i * N(m; mu_i, sigma_i); the expected distribution (use this against a histogram FWHM)",
            "peak_height": "sum w_i * exp(-0.5*((m-mu_i)/sigma_i)^2); unit-height form used by the 2026-11-03 session code that produced 75.4",
        },
        "inputs": {
            "summary_json": str(SUMMARY.relative_to(ROOT)).replace("\\", "/"),
            "summary_sha256": digest,
            "summary_mtime_utc": datetime.fromtimestamp(
                SUMMARY.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "train_report": str(TRAIN_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "pdg_mass_gev": M0,
            "min_window": MIN_WINDOW,
            "pt_edges": PT_EDGES,
            "eta_edges": ETA_EDGES,
            "fwhm_method": "1 keV grid over M0 +/- 90 MeV, linear interpolation at half maximum",
        },
        "cell_counts": {
            "usable": len(usable),
            "passing_min_window": len(passing),
            "train12": len(train12),
            "etaLT1p8": len(sets["etaLT1p8"]),
            "all_usable": len(usable),
        },
        "cells": [
            {
                "ieta": bin_index(s)[0],
                "ipt": bin_index(s)[1],
                "abseta": s["abseta"],
                "apt": s["apt"],
                "in_train12": bin_index(s) in train_keys,
                "n_window": float(s["n_window"]),
                "yield_events": float(s["fit"]["yield_events"]),
                "mu": float(s["fit"]["mu"]),
                "sigma": float(s["fit"]["sigma"]),
            }
            for s in usable
        ],
        "results": {},
        "cross_checks": {
            "data_raw_hist_fwhm_train12_cells_mev": 69.68,
            "source": "tmp/train12_fwhm.py on the 260,068-event fwhm_systematics sample",
            "data_bgsub_order1_2_3_mev": [60.85, 60.85, 60.85],
        },
        "reference_quotes": {
            "paper_75p4": 75.4,
            "paper_model": 68.6,
            "paper_data_bgsub": [60.8, 60.9, 64.2],
            "reviewer_alt": {"yield": 69.9, "n_window": 71.1, "equal": 75.0},
            "session_code_2026_11_03": 75.35,
        },
    }

    for name, cells in sets.items():
        block = {}
        for wkey in WEIGHTS:
            entry = {"mean_sigma_mev": round(
                2.355 * float(np.average(
                    [c["fit"]["sigma"] * 1000 for c in cells],
                    weights=[weight(c, wkey) for c in cells])), 3)}
            for norm in NORMS:
                entry[norm] = {
                    "pinned_pdg": round(mixture_fwhm(cells, wkey, True, norm), 3),
                    "free_mean": round(mixture_fwhm(cells, wkey, False, norm), 3),
                }
            block[wkey] = entry
        out["results"][name] = block

    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name in out["results"]:
        for wkey in WEIGHTS:
            e = out["results"][name][wkey]
            print(f"{name:10s} {wkey:13s} density {e['density']['free_mean']:7.2f} | peak_height {e['peak_height']['free_mean']:7.2f}")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
