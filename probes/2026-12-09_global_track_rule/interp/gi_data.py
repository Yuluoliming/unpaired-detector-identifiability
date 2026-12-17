# -*- coding: utf-8 -*-
"""Data histograms of the Upsilon and Z regions under the rule "both muons have a global track" (probe; CPU; data only).

Label: probe; exploratory numbers, not results.
Project owner 2026-12-09: Z and Upsilon data keep only pairs in which both muons have a stored impact parameter
(gt_common.has_ip: |dxy| < 50 cm, 0 < dxyErr < 10 cm per muon); the model is multiplied by the pass probability.
Layout and keys follow ni_data.npz / ho_data.npz: h[cell(20), pair-pT bin (H.NPT), mass bin], reconstructed pair pT from the
stored phi, mass bins H.edges(region).  Selection as ho_data.py: exactly two muons, both pT > 3.5, |eta| < 2.4 (cell >= 0);
Upsilon: steps (soft muon pT >= 8, hard >= 13 GeV), cells 2,3,7,8,12,13,17,18; Z: cells 4,8,9,13,14, no steps.
Keys:  <Ups|Z>_<os|ss>_all   every pair (no track requirement)
       <Ups|Z>_<os|ss>_glob  pairs with both muons having a global track (opposite AND same sign)
Known answer KA1 (written by the project lead before any run): the "_all" arrays reproduce the Upsilon and Z arrays of
ni_data.npz per region and sign: totals within 2 pairs, sum over bins of |difference| at most 40.
usage: python -B gi_data.py  ->  gi_data.npz, gi_data.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.dirname(HERE)
PROBES = os.path.dirname(GT)
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
for _p in (GT, os.path.join(PROBES, "2026-12-03_heldout_interpolation")):
    sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402
import gt_common as G  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

UPS_OS = ["D:/otus_program_data/dimuon_dxy_v1/upsilon_B.npz", "D:/otus_program_data/dimuon_dxy_v1/upsilon_C.npz"]
UPS_SS = ["D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08/ups_ss_B.npz", "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08/ups_ss_C.npz"]
Z_FILES = ["D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dmB.npz", "D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dmC.npz"]
COLS = ("m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "dxy1", "dxy2", "dxyErr1", "dxyErr2")


def load(path, want_sign=None):
    with np.load(path) as d:
        v = {k: np.asarray(d[k], dtype=np.float64) for k in COLS}
        if "os" in d.files:
            v["os"] = np.asarray(d["os"]).astype(bool)
    return v


def fill(h, cell, ptpair, m, sel, reg, cells):
    ed = H.edges(reg)
    s = sel & (m >= ed[0]) & (m < ed[-1]) & np.isin(cell, cells)
    if not s.any():
        return
    ipt = np.clip(np.searchsorted(H.PTE, ptpair[s], side="right") - 1, 0, H.NPT - 1)
    ib = np.clip(np.searchsorted(ed, m[s], side="right") - 1, 0, ed.size - 2)
    np.add.at(h, (cell[s], ipt, ib), 1.0)


def main():
    t0 = time.time()
    out, cnt = {}, {}
    for reg in ("Ups", "Z"):
        nb = H.edges(reg).size - 1
        for sg in ("os", "ss"):
            for ver in ("all", "glob"):
                out["%s_%s_%s" % (reg, sg, ver)] = np.zeros((20, H.NPT, nb))
            cnt["%s_%s" % (reg, sg)] = {"all": {}, "glob": {}}
    jobs = [("Ups", "os", UPS_OS), ("Ups", "ss", UPS_SS), ("Z", None, Z_FILES)]
    for reg, sg0, files in jobs:
        kind = H.REGIONS[reg][4]
        cells = H.ONIA_CELLS if kind == "onia" else H.Z_CELLS
        for p in files:
            v = load(p)
            cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
            lo, hi = np.minimum(v["pt1"], v["pt2"]), np.maximum(v["pt1"], v["pt2"])
            base = cell >= 0
            if kind == "onia":
                base = base & (lo >= 8.0) & (hi >= 13.0)
            ptp = np.hypot(v["pt1"] * np.cos(v["phi1"]) + v["pt2"] * np.cos(v["phi2"]), v["pt1"] * np.sin(v["phi1"]) + v["pt2"] * np.sin(v["phi2"]))
            gl = G.has_ip(v["dxy1"], v["dxy2"], v["dxyErr1"], v["dxyErr2"])
            signs = {sg0: np.ones(cell.size, bool)} if sg0 else {"os": v["os"], "ss": ~v["os"]}
            for sg, ssel in signs.items():
                for ver, sel in (("all", base & ssel), ("glob", base & ssel & gl)):
                    fill(out["%s_%s_%s" % (reg, sg, ver)], cell, ptp, v["m"], sel, reg, cells)
                    # counts inside the histogram range, per cell
                    ed = H.edges(reg)
                    inr = sel & (v["m"] >= ed[0]) & (v["m"] < ed[-1]) & np.isin(cell, cells)
                    for c in cells:
                        cnt["%s_%s" % (reg, sg)][ver][c] = cnt["%s_%s" % (reg, sg)][ver].get(c, 0) + int((inr & (cell == c)).sum())
            print("  %s: %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    ref = np.load(os.path.join(NI_DIR, "ni_data.npz"))
    K, ok = {}, True
    for reg in ("Ups", "Z"):
        for sg in ("os", "ss"):
            a, b = out["%s_%s_all" % (reg, sg)], ref["%s_%s" % (reg, sg)]
            r = {"total_all": float(a.sum()), "total_ni_data": float(b.sum()), "sum_abs_difference": float(np.abs(a - b).sum())}
            r["pass"] = bool(abs(r["total_all"] - r["total_ni_data"]) <= 2 and r["sum_abs_difference"] <= 40)
            ok = ok and r["pass"]
            K["%s_%s" % (reg, sg)] = r
    K["pass"] = bool(ok)
    np.savez_compressed(os.path.join(HERE, "gi_data.npz"), **out)
    summ = {}
    for k, d in cnt.items():
        a, g = d["all"], d["glob"]
        tot_a, tot_g = sum(a.values()), sum(g.values())
        summ[k] = {"all": tot_a, "kept": tot_g, "fraction": tot_g / tot_a, "by_cell": {str(c): {"all": a[c], "kept": g[c], "fraction": g[c] / a[c] if a[c] else None} for c in a}}
    rep = {"label": "probe; data only; exploratory", "known_answer_KA1": K, "counts": summ, "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(HERE, "gi_data.json"), "w", encoding="utf-8"), indent=1)
    print("KA1: " + json.dumps(K))
    for k, d in summ.items():
        print("%-7s all %9d kept %9d fraction %.4f" % (k, d["all"], d["kept"], d["fraction"]))
        print("   " + " ".join("c%s %.4f" % (c, x["fraction"]) for c, x in d["by_cell"].items()))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
