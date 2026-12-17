#!/usr/bin/env python3.10
"""Refit the Z anchor from the saved mass histograms with the corrected yield.

The Gaussian yield closed form is exact for the narrow resonances.  For the Z it
was applied to a Voigt line shape, whose integral is not A*sigma*sqrt(2 pi).
This script re-runs only the Z fits (inclusive and per cell) from
work/hists/anchor_mass_hists.npz and writes a new file; the authoritative
results/anchoring/summary.json is never modified.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import measure_anchor as ma  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hist", default=str(ma.HIST_OUT / "anchor_mass_hists.npz"))
    ap.add_argument("--out", default=str(ma.RES_OUT / "summary_z_voigt_yield.json"))
    args = ap.parse_args()

    t0 = time.time()
    with np.load(args.hist) as z:
        h = z["h_z"]
        edges = z["m_edges_z"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    spec = ma.REGIONS["z"]
    kind = "voigt"

    tot = h.sum(axis=(1, 2))
    print(f"Z inclusive: n_in_window={tot.sum():,}")
    incl = ma.fit_slice(tot, centers, spec, kind=kind, tag="z/inclusive",
                        pdg=ma.RESONANCES["z"].mass)
    slices = []
    for ie in range(len(ma.ETA_EDGES) - 1):
        for ip in range(len(ma.PT_EDGES) - 1):
            stot = h[:, ie, ip]
            if stot.sum() < 5000:
                continue
            r = ma.fit_slice(stot, centers, spec, kind=kind,
                             tag=f"z/eta{ie}pt{ip}", pdg=ma.RESONANCES["z"].mass)
            if not r.get("fit"):
                continue
            r.update({"abseta": [float(ma.ETA_EDGES[ie]), float(ma.ETA_EDGES[ie + 1])],
                      "apt": [float(ma.PT_EDGES[ip]), float(ma.PT_EDGES[ip + 1])]})
            slices.append(r)

    n_use = sum(1 for r in slices if r.get("usable"))
    out = {
        "note": ("Z anchor refit with the Voigt yield obtained by numerical "
                 "integration over the fit window; non-Z regions are unchanged."),
        "histogram": str(Path(args.hist)),
        "yield_method": "integral of A*voigt_profile over [fit_lo, fit_hi] divided by bin width",
        "regions": {
            "z": {
                "inclusive": incl,
                "natural_width": spec["natural"],
                "slices": slices,
                "n_usable_slices": n_use,
            }
        },
        "fit_errors": ma.FIT_ERRORS[:100],
        "elapsed_s": round(time.time() - t0, 2),
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {outp}")
    print(f"Z slices: {len(slices)}, usable: {n_use}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
