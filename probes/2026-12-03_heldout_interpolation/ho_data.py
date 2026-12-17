# -*- coding: utf-8 -*-
"""Data histograms of the held-out interpolation probe (probe, sandbox).

Selection (same on model): exactly two muons (nMuon == 2), opposite sign (dimuon_pairs_v1) or same sign
(dimuon_pairs_ss_v1), both pT > 3.5, |eta| < 2.4 (grid.assign cell >= 0).  Onia regions: soft muon pT >= 8 and hard
muon pT >= 13 GeV, cells 2,3,7,8,12,13,17,18.  Z: cells 4,8,9,13,14, no step.
Output ho_data.npz: for each region and sign  h[cell(20), ptbin(NPT), massbin]  (pair pT = data column 'pt').
Known answer KD: J/psi, hard window 2.95-3.25, OS, eight cells above the steps = 1,961,029 pairs (given by the coordinator).
Run: python -B ho_data.py  (no arguments)
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402


def main():
    out = {}
    count = {"Jpsi_window_OS": 0, "Jpsi_window_SS": 0}
    for sign, folder in (("os", "dimuon_pairs_v1"), ("ss", "dimuon_pairs_ss_v1")):
        for reg in H.REGIONS:
            ed = H.edges(reg)
            out["%s_%s" % (reg, sign)] = np.zeros((20, H.NPT, ed.size - 1))
        for p in sorted(glob.glob(os.path.join(H.DATADIR, folder, "part-*.npz"))):
            with np.load(p) as d:
                v = {k: np.asarray(d[k], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2", "m", "pt")}
                nm = np.asarray(d["nMuon"])
            a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
            cell = np.asarray(a["cell"])
            lo, hi = np.minimum(v["pt1"], v["pt2"]), np.maximum(v["pt1"], v["pt2"])
            ok = (nm == 2) & (cell >= 0)
            steps = ok & (lo >= 8.0) & (hi >= 13.0)
            ipt = np.clip(np.searchsorted(H.PTE, v["pt"], side="right") - 1, 0, H.NPT - 1)
            for reg, (rlo, rhi, w, f, kind) in H.REGIONS.items():
                ed = H.edges(reg)
                cs = H.ONIA_CELLS if kind == "onia" else H.Z_CELLS
                sel = (steps if kind == "onia" else ok) & (v["m"] >= ed[0]) & (v["m"] < ed[-1]) & np.isin(cell, cs)
                if not sel.any():
                    continue
                ib = np.clip(np.searchsorted(ed, v["m"][sel], side="right") - 1, 0, ed.size - 2)
                np.add.at(out["%s_%s" % (reg, sign)], (cell[sel], ipt[sel], ib), 1.0)
            wsel = steps & np.isin(cell, H.ONIA_CELLS) & (v["m"] >= 2.95) & (v["m"] < 3.25)
            count["Jpsi_window_" + sign.upper()] += int(wsel.sum())
    np.savez_compressed(os.path.join(H.HERE, "ho_data.npz"), **out)
    ok = count["Jpsi_window_OS"] == 1961029
    count["KD_met"] = bool(ok)
    json.dump(count, open(os.path.join(H.HERE, "ho_data_count.json"), "w"), indent=1)
    print(count)
    for k, h in out.items():
        print(k, h.sum())


if __name__ == "__main__":
    main()
