"""W2: estimator B applied cell by cell, then the 12 cells are summed.

For each training cell the sideband polynomial (orders 1,2,3) is fitted to
|m-M0| > 60 MeV, subtracted, and the background-subtracted histograms are
added.  Because the cells are added as counts, the mixture is yield-weighted.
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
    rep = {"m0_GeV": C.M0, "n_cells": len(C.TRAIN_CELLS),
           "cells": [], "orders": {}}
    shapes = {}
    for order in (1, 2, 3):
        tot = np.zeros_like(c, dtype=float)
        for ie, ip in C.TRAIN_CELLS:
            hc = C.cell_hist(h, ie, ip)
            sub, bg, coeff = C.poly_subtract(hc, c, order)
            tot += sub
            if order == 2:
                rep["cells"].append({
                    "ie": ie, "ip": ip,
                    "abseta": [float(C.ETA_EDGES[ie]), float(C.ETA_EDGES[ie + 1])],
                    "apt": [float(C.PT_EDGES[ip]), float(C.PT_EDGES[ip + 1])],
                    "n_window": float(hc.sum()),
                    "bkg_at_M0_per_bin": float(np.polyval(coeff, C.M0)),
                    "raw_fwhm_MeV": C.fwhm(hc, c) * 1000,
                    "sub_fwhm_MeV": C.fwhm(sub, c) * 1000,
                })
        shapes[f"order_{order}"] = tot
        rep["orders"][f"order_{order}"] = {
            "sum_fwhm_MeV": C.fwhm(tot, c) * 1000,
            "sum_counts": float(tot.sum()),
            "min_bin": float(tot.min()),
            "n_negative_bins": int((tot < 0).sum()),
        }
        print(order, rep["orders"][f"order_{order}"])
    # reference: same 12 cells, no background subtraction
    raw12 = sum(C.cell_hist(h, ie, ip) for ie, ip in C.TRAIN_CELLS)
    rep["raw_sum_fwhm_MeV"] = C.fwhm(raw12, c) * 1000
    rep["raw_sum_counts"] = float(raw12.sum())
    C.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "w2_cellwise_shapes.npz",
                        centers=c, raw12=raw12,
                        **{f"sub_{k}": v for k, v in shapes.items()})
    C.write_json("w2_cellwise_estimatorB.json", rep)
    print("raw12", rep["raw_sum_fwhm_MeV"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
