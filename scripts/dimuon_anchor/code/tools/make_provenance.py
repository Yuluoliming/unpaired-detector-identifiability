#!/usr/bin/env python3.10
"""Recompute paper-number provenance values from archived anchor histograms.

Writes results/provenance/<quantity>.json with the value, the exact array
element and bin window used, and a SHA-256 of the input file.  These files are
the published sources for the two histogram-count quantities that previously
lived only in internal notes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "provenance"
CELL = {"ieta": 3, "ipt": 4, "abseta": [1.8, 2.4], "apt": [40.0, 200.0]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not HISTS.exists():
        raise SystemExit("missing histogram file: %s" % HISTS)
    with np.load(HISTS, allow_pickle=True) as z:
        h = np.asarray(z["h_jpsi"])
        edges = np.asarray(z["m_edges_jpsi"], dtype=float)
    if h.shape != (2100, 4, 5):
        raise SystemExit("unexpected h_jpsi shape: %r" % (h.shape,))
    ie, ip = CELL["ieta"], CELL["ipt"]
    n_total = int(round(float(h[:, ie, ip].sum())))
    # 0.5 MeV bins; the upper edge of the last bin is 3.2 GeV up to float noise.
    lo = 3.0
    hi = 3.2
    sel = (edges[:-1] >= lo - 1e-9) & (edges[1:] <= hi + 1e-9)
    n_window = int(round(float(h[sel, ie, ip].sum())))
    digest = sha256(HISTS)
    OUT.mkdir(parents=True, exist_ok=True)

    common = {
        "source": "D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz",
        "source_sha256": digest,
        "array": "h_jpsi",
        "cell": CELL,
        "mass_bin_width_GeV": 0.0005,
        "method": "sum of the named histogram over the stated mass bins; no fit",
    }
    jobs = {
        "n_11368_raw": {
            **common,
            "value": n_total,
            "window_GeV": [float(edges[0]), float(edges[-1])],
            "definition": "data entries in the fourth high-pT cell (abseta 1.8-2.4, apt 40-200 GeV), full stored mass range",
        },
        "counts_2358_raw": {
            **common,
            "value": n_window,
            "window_GeV": [lo, hi],
            "window_bin_selection": "3.0 <= lower edge and upper edge <= 3.2 GeV (400 bins)",
            "definition": "counts between 3.0 and 3.2 GeV in the fourth high-pT cell",
        },
    }
    for name, rec in jobs.items():
        path = OUT / (name + ".json")
        path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote %s value=%s" % (path.relative_to(ROOT), rec["value"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
