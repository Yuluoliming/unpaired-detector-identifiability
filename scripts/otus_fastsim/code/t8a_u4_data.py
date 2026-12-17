# -*- coding: utf-8 -*-
"""T8a U4 step 1b: histogram the dimuon data in the D48 anchor grid.

Reads the read-only pair dataset (dimuon_anchor/work/datasets/dimuon_pairs_v1),
assigns every pair to a D48 cell with otus_fastsim.anchors.cells (grid-outside
pairs are DISCARDED, never clipped) and stores, per region, the mass histogram of
every cell plus the number of pairs per cell.

Output: work/anchors/data_hist_v2.npz with
  regions: jpsi, psi2s, ups (8.5-11.0 for the joint Upsilon fit), z
  arrays: hist_<region> (n_cells, n_bins), edges_<region> (n_bins+1),
          n_window_<region> (n_cells,), and the bookkeeping scalars.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from otus_fastsim.anchors import cells as grid

PAIRS = Path(r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1")
OUT = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "data_hist_v2.npz"
META = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_data_hist.json"

REGIONS = {
    "jpsi": (2.60, 3.55, 0.0005),
    "psi2s": (3.50, 4.05, 0.0010),
    "ups": (8.50, 11.00, 0.0010),
    "z": (70.0, 110.0, 0.02),
}


def region_edges(lo, hi, width):
    n = int(round((hi - lo) / width))
    return lo + width * np.arange(n + 1)


def main() -> int:
    t0 = time.time()
    shards = sorted(PAIRS.glob("part-*.npz"))
    if not shards:
        raise SystemExit(f"no shards under {PAIRS}")
    n_cells = grid.N_CELLS
    bins = {k: region_edges(*v) for k, v in REGIONS.items()}
    nb = {k: len(v) - 1 for k, v in bins.items()}
    hist = {k: np.zeros((n_cells, nb[k]), dtype=np.float64) for k in REGIONS}
    n_window = {k: np.zeros(n_cells, dtype=np.int64) for k in REGIONS}
    n_pairs = 0
    n_valid = 0
    n_outside = 0
    n_sel_fail = 0
    per_shard = []
    for i, path in enumerate(shards, 1):
        ts = time.time()
        with np.load(path) as z:
            pt1 = z["pt1"].astype(np.float64)
            eta1 = z["eta1"].astype(np.float64)
            pt2 = z["pt2"].astype(np.float64)
            eta2 = z["eta2"].astype(np.float64)
            m = z["m"].astype(np.float64)
        a = grid.assign(pt1, eta1, pt2, eta2)
        valid = a["valid"]
        sel = (pt1 > grid.MUON_PT_MIN) & (np.abs(eta1) < grid.MUON_ABS_ETA_MAX) \
            & (pt2 > grid.MUON_PT_MIN) & (np.abs(eta2) < grid.MUON_ABS_ETA_MAX)
        n_sel_fail += int(np.count_nonzero(~sel))
        cell = a["cell"].astype(np.int64)
        idx = np.nonzero(valid)[0]
        n_pairs += int(m.size)
        n_valid += int(idx.size)
        n_outside += int(m.size - idx.size)
        cv = cell[idx]
        mv = m[idx]
        for key, (lo, hi, width) in REGIONS.items():
            b = np.floor((mv - lo) / width).astype(np.int64)
            inside = (b >= 0) & (b < nb[key])
            flat = cv[inside] * nb[key] + b[inside]
            hist[key] += np.bincount(flat, minlength=n_cells * nb[key]).reshape(
                n_cells, nb[key]).astype(np.float64)
            n_window[key] += np.bincount(cv[inside], minlength=n_cells)
        per_shard.append({"shard": path.name, "n_rows": int(m.size),
                          "n_valid": int(idx.size),
                          "wall_s": round(time.time() - ts, 2)})
        if i % 5 == 0 or i == len(shards):
            print(f"shard {i}/{len(shards)} rows={m.size} valid={idx.size} "
                  f"elapsed={time.time() - t0:.1f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for key in REGIONS:
        payload[f"hist_{key}"] = hist[key]
        payload[f"edges_{key}"] = bins[key]
        payload[f"n_window_{key}"] = n_window[key]
    np.savez_compressed(
        OUT,
        n_pairs=np.int64(n_pairs),
        n_valid=np.int64(n_valid),
        n_outside=np.int64(n_outside),
        n_sel_fail=np.int64(n_sel_fail),
        pt_edges=np.asarray(grid.PT_EDGES),
        eta_edges=np.asarray(grid.ETA_EDGES),
        **payload,
    )
    meta = {
        "task": "T8a U4 step 1b: data histograms on the D48 grid",
        "dataset": str(PAIRS),
        "n_shards": len(shards),
        "n_pairs": n_pairs,
        "n_valid": n_valid,
        "n_outside_grid_discarded": n_outside,
        "n_muon_selection_fail": n_sel_fail,
        "grid": {"eta_edges": [float(v) for v in grid.ETA_EDGES],
                 "pt_edges": [float(v) for v in grid.PT_EDGES],
                 "n_cells": grid.N_CELLS,
                 "onia_cells": [grid.cell_label(*c) for c in grid.ONIA_CELLS],
                 "z_cells": [grid.cell_label(*c) for c in grid.Z_CELLS],
                 "rule": "outside grid discarded, never clipped (D48)"},
        "regions": {k: {"window": list(REGIONS[k][:2]), "bin_width": REGIONS[k][2],
                        "n_bins": int(nb[k])} for k in REGIONS},
        "n_window": {k: {grid.cell_label(*grid.cell_from_index(c)): int(n_window[k][c])
                         for c in range(n_cells)} for k in REGIONS},
        "per_shard": per_shard,
        "wall_s": round(time.time() - t0, 2),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"pairs={n_pairs} valid={n_valid} outside={n_outside} "
          f"sel_fail={n_sel_fail} wall={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())