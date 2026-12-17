# -*- coding: utf-8 -*-
"""T8a U4 (D51) new-model fits for the Z: Voigt with gamma fixed to Gamma_Z/2.

Data only (Poisson likelihood) on the 8 D48 Z cells, exponential background.
Also repeats every fit with both window ends narrowed by 10% as the
pre-registered stability check.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from otus_fastsim.anchors import cells as grid
from otus_fastsim.anchors import fit as af

HIST = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "data_hist_v2.npz"
UPSTREAM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json")
OUT_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_anchor_fits.json"
OUT_CSV = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "anchors_v2_z.csv"


def narrow(region_window):
    lo, hi = region_window
    d = 0.1 * (hi - lo)
    return (lo + d, hi - d)


def main() -> int:
    t0 = time.time()
    d = np.load(HIST)
    lo, hi, width = af.WINDOWS["z"]
    edges = d["edges_z"]
    counts_all = d["hist_z"]
    z_cells = list(grid.Z_CELLS)
    up = json.loads(UPSTREAM.read_text(encoding="utf-8"))
    up_slices = {}
    for sl in up["regions"]["z"]["slices"]:
        key = (round(float(sl["abseta"][0]), 6), round(float(sl["apt"][0]), 6))
        up_slices[key] = sl
    rows = []
    cells_out = {}
    for (ieta, ipt) in z_cells:
        c = grid.cell_index(ieta, ipt)
        label = grid.cell_label(ieta, ipt)
        counts = counts_all[c]
        n_window = float(counts.sum())
        rec = {"ieta": ieta, "ipt": ipt, "label": label,
               "abseta": [float(grid.ETA_EDGES[ieta]), float(grid.ETA_EDGES[ieta + 1])],
               "apt": [float(grid.PT_EDGES[ipt]), float(grid.PT_EDGES[ipt + 1])],
               "n_window": n_window}
        res = af.fit_poisson_data(counts, "z", background="exponential", tag=label)
        rec["nominal"] = res.as_dict()
        f_lo, f_hi = narrow((lo, hi))
        res_n = af.fit_poisson_data(counts, "z", background="exponential",
                                    fit_range=(f_lo, f_hi), tag=label + "_narrow")
        rec["narrow"] = res_n.as_dict()
        # upstream comparison for the same kinematic cell
        u = up_slices.get((round(float(grid.ETA_EDGES[ieta]), 6),
                          round(float(grid.PT_EDGES[ipt]), 6)))
        if u is not None:
            rec["upstream"] = {"mu": u["fit"]["mu"], "mu_err": u["fit"]["mu_err"],
                               "sigma": u["fit"]["sigma"],
                               "sigma_err": u["fit"]["sigma_err"],
                               "gamma": u["fit"]["gamma"], "n_window": u["n_window"],
                               "usable": u.get("usable")}
        else:
            rec["upstream"] = None
        cells_out[label] = rec
        row = {
            "ieta": ieta, "ipt": ipt, "n_window": n_window,
            "mu_MeV": res.params[1] * 1000.0,
            "mu_err_MeV": res.errors[1] * 1000.0,
            "sigma_MeV": res.params[2] * 1000.0,
            "sigma_err_MeV": res.errors[2] * 1000.0,
            "yield": res.yields["signal"], "chi2_ndf": res.chi2_ndf,
            "ndf": res.ndf, "converged": res.converged,
            "sigma_at_bound": bool(res.at_bound.get("p2_at_lower", False)
                                   or res.at_bound.get("p2_at_upper", False)),
            "mu_narrow_MeV": res_n.params[1] * 1000.0,
            "sigma_narrow_MeV": res_n.params[2] * 1000.0,
        }
        rows.append(row)
        print("%s n=%.0f mu=%.2f MeV sig=%.2f MeV chi2/ndf=%.3f conv=%s"
              % (label, n_window, row["mu_MeV"], row["sigma_MeV"],
                 row["chi2_ndf"], res.converged), flush=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    payload = {
        "task": "T8a U4 (D51) new-model anchor fits, Z only (Voigt, gamma fixed)",
        "model": {"region": "z", "shape": "voigt",
                  "gamma_fixed_GeV": 0.5 * af.NATURAL_WIDTH["z"],
                  "gamma_note": "scipy voigt_profile gamma is the Lorentzian HWHM; "
                                "Gamma_Z/2 = 1.2476 GeV",
                  "background": "exponential", "objective": "poisson_deviance",
                  "window": [lo, hi], "bin_width": width},
        "data": {"hist": str(HIST), "n_shards": 19},
        "cells": cells_out,
        "rows": rows,
        "stability": {"variant": "window narrowed by 10% at both ends",
                      "range": [narrow((lo, hi))[0], narrow((lo, hi))[1]]},
        "wall_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())