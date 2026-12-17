# -*- coding: utf-8 -*-
"""Diagnostic: profile-seeded vs multi-start joint Upsilon fit on C-onia O-chain cells.

Not a result artifact: writes work/u6_ups_profile.json for the report's evidence trail.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "src"))

from otus_fastsim.anchors.fit import WINDOWS, multi_start, profile_start_upsilon

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    shape = json.load(open(os.path.join(PROJECT, "work", "anchors", "shape_params_v2_ups.json"), encoding="utf-8"))
    alpha, nn = float(shape["ups1s"]["alpha"]), float(shape["ups1s"]["n"])
    lo, hi, step = WINDOWS["ups"]
    nb = int(round((hi - lo) / step))
    d = np.load(os.path.join(PROJECT, "work", "closure", "chain_o_conia_ups1s.npz"))
    pre = "ups__" if "ups__global_bin" in d.files else ""
    gb = d[pre + "global_bin"].astype(np.int64)
    w = d[pre + "weight"].astype(np.float64)
    cell = gb // nb
    idx = gb - cell * nb
    c = np.zeros((20, nb)); s2 = np.zeros((20, nb))
    np.add.at(c, (cell, idx), w); np.add.at(s2, (cell, idx), w * w)
    t0 = time.time()
    rows = []
    for ieta in (0, 1, 2, 3):
        for ipt in (1, 2, 3):
            cid = ieta * 5 + ipt
            y, v = c[cid], s2[cid]
            if y.sum() <= 0.0:
                continue
            ms = multi_start(lambda *a, **k: __import__("otus_fastsim.anchors.fit", fromlist=["x"]).fit_upsilon_joint(*a, **k),
                             y, alpha=alpha, n=nn, sumw2=v, tag="o")
            ps = profile_start_upsilon(y, alpha=alpha, n=nn, sumw2=v, tag="o")
            rows.append({"cell": cid, "ieta": ieta, "ipt": ipt, "sumw": float(y.sum()),
                         "multi_start": {"sigma": float(ms.params[4]), "mu": float(ms.params[3]),
                                         "objective": float(ms.objective)},
                         "profile_start": {"sigma": float(ps.params[4]), "mu": float(ps.params[3]),
                                           "objective": float(ps.objective),
                                           "scan_best_sigma": ps.extra["sigma_profile_scan_best"],
                                           "refine_seeds": ps.extra["sigma_profile_refine_seeds"]}})
            print("cell %2d (e%d_p%d) sumw=%9.1f | multi sigma=%.5f obj=%.4e | profile sigma=%.5f obj=%.4e"
                  % (cid, ieta, ipt, y.sum(), ms.params[4], ms.objective, ps.params[4], ps.objective),
                  flush=True)
    out = {"task": "T8a", "kind": "diagnostic", "chain": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz",
           "region": "ups1s", "alpha": alpha, "n": nn, "grid": "UPSILON_SIGMA_GRID 0.01..0.30",
           "rows": rows, "wall_s": round(time.time() - t0, 1)}
    with open(os.path.join(PROJECT, "work", "u6_ups_profile.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("wrote work/u6_ups_profile.json wall=%.1f s" % out["wall_s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
