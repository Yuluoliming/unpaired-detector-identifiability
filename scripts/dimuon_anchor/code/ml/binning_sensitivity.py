"""Does the cell granularity change the measured resolution?

A cell is finite and the true resolution varies inside it, so a cell reports a
*mixture* line shape rather than the resolution at its centre. A coarse grid mixes
more than a fine one. This measures the size of the effect by fitting the same
events on two grids.

Grid A is the paper's. Grid B splits every pT bin at its geometric midpoint, so each
A-cell contains exactly two B-cells. The comparison is

    sigma_A                     what the paper uses
    sqrt(<sigma_B^2>)           the mixture predicted from the fine bins

If they agree to well inside the 0.43% anchor precision, the granularity does not
bias the measurement.

Run:  python code/ml/binning_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES, REGIONS, fit_slice  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "binning_sensitivity.json"
M0 = RESONANCES["jpsi"].mass
PT_FINE = np.array([3.5, 4.2, 5.0, 6.3, 8.0, 11.0, 15.0, 24.5, 40.0, 86.0, 200.0])


SPEC = REGIONS["jpsi"]
LO, HI = SPEC["fit"]
# the histogram must use the anchor table's own bin width, or the 30 MeV peak is
# averaged over a 16 MeV bin
BINW = float(SPEC["m_edges"][1] - SPEC["m_edges"][0])
NB = int(round((HI - LO) / BINW))


def width_of(m_sel, lo, hi, min_events=1500):
    if m_sel.size < min_events:
        return None
    counts, edges = np.histogram(m_sel, bins=NB, range=(LO, HI))
    centres = 0.5 * (edges[:-1] + edges[1:])
    r = fit_slice(counts, centres, SPEC, kind="gauss", tag="binning")
    f = r.get("fit")
    if not f:
        return None
    sig = float(f["sigma"])
    # a J/psi core narrower than 5 MeV is a failed fit, not a measurement: the
    # detector resolution here is 20-60 MeV and the fit has a hard lower bound
    return sig if sig >= 0.005 else None


def main() -> int:
    lo, hi = LO, HI
    d = load_window(lo, hi, cap=6_000_000)
    m = d["m"]
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    print(f"{m.size:,} pairs in the J/psi window")

    def sel_of(e_lo, e_hi, p_lo, p_hi):
        return ((abseta >= e_lo) & (abseta < e_hi) & (apt >= p_lo) & (apt < p_hi))

    # geometric midpoint of each coarse pT bin
    mid = np.sqrt(PT_EDGES[:-1] * PT_EDGES[1:])

    rows = []
    skipped = []
    print(f"\n{'|eta|':>12s} {'pT coarse':>15s} {'sig_A':>8s} {'mix':>8s} {'ratio':>7s} {'dev':>7s}")
    for ie in range(len(ETA_EDGES) - 1):
        for ip in range(len(PT_EDGES) - 1):
            e_lo, e_hi = ETA_EDGES[ie], ETA_EDGES[ie + 1]
            p_lo, p_hi = PT_EDGES[ip], PT_EDGES[ip + 1]
            sA = width_of(m[sel_of(e_lo, e_hi, p_lo, p_hi)], lo, hi)
            if sA is None:
                continue
            sB, wB = [], []
            for a, b in ((p_lo, mid[ip]), (mid[ip], p_hi)):
                sel = sel_of(e_lo, e_hi, a, b)
                s = width_of(m[sel], lo, hi)
                if s is None:
                    continue
                sB.append(s)
                wB.append(int(sel.sum()))
            if len(sB) < 2:
                # one of the two fine sub-bins failed; the cell cannot be tested
                skipped.append({"ieta": ie, "ipt": ip,
                                "reason": "a fine sub-bin fit failed"})
                continue
            sB = np.array(sB)
            wB = np.array(wB, float)
            mix = float(np.sqrt(np.sum(wB * sB ** 2) / wB.sum()))
            dev = (sA / mix - 1.0) * 100
            rows.append({"ieta": ie, "ipt": ip,
                         "eta": [float(e_lo), float(e_hi)],
                         "pt": [float(p_lo), float(p_hi)],
                         "sigma_coarse_MeV": sA * 1000,
                         "sigma_mixture_MeV": mix * 1000,
                         "sigma_fine_MeV": (sB * 1000).tolist(),
                         "deviation_pct": dev})
            print(f"{str([e_lo,e_hi]):>12s} {str([p_lo,p_hi]):>15s} {sA*1000:8.1f} "
                  f"{mix*1000:8.1f} {sA/mix:7.3f} {dev:+6.2f}%")

    if not rows:
        print("no cell produced both grids")
        return 1
    dev = np.array([r["deviation_pct"] for r in rows])
    print(f"\n  deviation of the coarse width from the fine-bin mixture")
    print(f"    median {np.median(dev):+.2f}%   range {dev.min():+.2f} to {dev.max():+.2f}%")
    print(f"    |deviation| > 0.43% (the median anchor precision) in "
          f"{int(np.sum(np.abs(dev) > 0.43))} of {len(dev)} cells")

    rep = {"n_cells": len(rows), "n_skipped": len(skipped), "skipped": skipped,
           "grid_fine_pT": PT_FINE.tolist(),
           "deviation_pct": {"median": float(np.median(dev)),
                             "min": float(dev.min()), "max": float(dev.max())},
           "n_beyond_anchor_precision": int(np.sum(np.abs(dev) > 0.43)),
           "rows": rows,
           "reading": ("the coarse cell reports a mixture of the resolutions inside it; "
                       "a deviation from the fine-bin prediction is the size of the "
                       "granularity bias on the measured resolution")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
