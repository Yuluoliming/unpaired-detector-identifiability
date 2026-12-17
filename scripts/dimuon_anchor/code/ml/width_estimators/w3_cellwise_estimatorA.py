"""W3: estimator-A background model only, cell by cell, then summed.

Each training cell is fitted with the estimator-A form (Gaussian + quadratic).
Only the quadratic background is subtracted; the Gaussian is not used to
replace the data.  The 12 residual histograms are added (yield weighting) and
the FWHM of the sum is measured.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def main():
    h, edges, c = C.load_anchor()
    rep = {"m0_GeV": C.M0, "n_cells": len(C.TRAIN_CELLS), "cells": []}
    tot = np.zeros_like(c, dtype=float)
    resid_cells = np.zeros((len(c), len(C.TRAIN_CELLS)), dtype=float)
    model_mix = np.zeros(6001, dtype=float)
    grid = np.linspace(C.M0 - 0.15, C.M0 + 0.15, 6001)
    for ie, ip in C.TRAIN_CELLS:
        hc = C.cell_hist(h, ie, ip)
        fit = C.fit_gauss_poly(hc, c)
        A, mu, sig, b0, b1, b2 = fit["params"]
        d = c - fit["x0"]
        bg = b0 + b1 * d + b2 * d * d
        resid = hc - bg
        resid_cells[:, len(rep['cells'])] = resid
        tot += resid
        model_mix += A * np.exp(-0.5 * ((grid - mu) / sig) ** 2)
        rep["cells"].append({
            "ie": ie, "ip": ip,
            "abseta": [float(C.ETA_EDGES[ie]), float(C.ETA_EDGES[ie + 1])],
            "apt": [float(C.PT_EDGES[ip]), float(C.PT_EDGES[ip + 1])],
            "n_window": float(hc.sum()),
            "A": float(A), "mu_GeV": float(mu), "sigma_MeV": float(sig * 1000),
            "b0": float(b0), "b1": float(b1), "b2": float(b2),
            "bg_at_M0_per_bin": C.bg_height_at_m0(fit["params"], fit["x0"]),
            "raw_fwhm_MeV": C.fwhm(hc, c) * 1000,
            "resid_fwhm_MeV": C.fwhm(resid, c) * 1000,
        })
    rep["sum_residual_fwhm_MeV"] = C.fwhm(tot, c) * 1000
    rep["sum_residual_counts"] = float(tot.sum())
    rep["sum_residual_n_negative_bins"] = int((tot < 0).sum())
    rep["gaussian_mixture_fwhm_MeV"] = C.fwhm(model_mix, grid) * 1000
    rep["gaussian_mixture_2p355_sigma_MeV"] = rep["gaussian_mixture_fwhm_MeV"]
    raw12 = sum(C.cell_hist(h, ie, ip) for ie, ip in C.TRAIN_CELLS)
    rep["raw_sum_fwhm_MeV"] = C.fwhm(raw12, c) * 1000
    C.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "w3_cellwise_estimatorA.npz",
                        centers=c, raw12=raw12, residual_sum=tot,
                        resid_cells=resid_cells)
    C.write_json("w3_cellwise_estimatorA.json", rep)
    print("sum residual FWHM", rep["sum_residual_fwhm_MeV"],
          "gauss mix", rep["gaussian_mixture_fwhm_MeV"],
          "raw12", rep["raw_sum_fwhm_MeV"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
