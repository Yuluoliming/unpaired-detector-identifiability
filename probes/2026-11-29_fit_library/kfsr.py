# -*- coding: utf-8 -*-
"""How much of the J/psi model's low-mass tail is already in the gun, and how much the kernel adds.

kcore.py measured the data's core (|m - m_Jpsi| < 40 MeV) minus its wide-window mean: 7.0 to 9.5 MeV, and flat in
pair pT.  kcore2.py measured the same for the model the fit uses (JPG2 pool through the kernel at the fitted
theta): 1.7 to 7.0 MeV, falling with pT.  The fit's mass scale a follows the wide-window mean, so where the tail
comes from decides whether the model can be fixed by a generator-level weight or only in the kernel.

This probe reads the gun files themselves.  The file's own mass column is generated-level (FSR photons are
included, the detector is not: no kernel has been applied), so measuring the same interval on it separates
  (i) the tail the gun's FSR already carries, from
  (ii) the part the kernel's smearing puts in.
No weights are applied: this is a shape question, and the weight only moves rows between cells.

Predictions, written before running (2026-11-29 09:4x PST; sandbox numbers, not to be quoted):
  P1  the gun's wide-window mean sits below 3.0969 GeV by 0.3 to 1.5 MeV (FSR lowers the pair mass), 0.8
  P2  the gun's core-minus-wide interval is 1 to 3 MeV in every cell, i.e. below the data's 7.0 to 9.5, 0.6
  P3  rows with an FSR photon sit 2 to 8 MeV below rows without one, and 20 to 60 per cent of rows have one, 0.6
  P4  the kernel output's interval (kcore2) exceeds the gun's in at least six of the eight cells, i.e. the kernel
      spreads mass downward rather than narrowing the distribution, 0.5

usage: python -B kfsr.py [n_files]   (no GPU).  Writes kfsr.json.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import weight_probe as P1  # noqa: E402

DATA = "D:/otus_program_data/JPG2"
OUT = os.path.join(HERE, "kfsr.json")
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
        "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
MWIN = (2.60, 3.55)
LO_CUT = (7.5, 12.5)
STEPS = (8.0, 13.0)
WIN = (2.95, 3.25)
POLE = 3.0969
CORE = 0.040
N_FILES = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def one_file(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(COLS)).astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(COLS)}
    v["q1"], v["q2"] = -v["q1"], -v["q2"]
    lo = np.minimum(v["pt1"], v["pt2"])
    hi = np.maximum(v["pt1"], v["pt2"])
    pre = (v["m"] >= MWIN[0]) & (v["m"] < MWIN[1]) & (lo >= LO_CUT[0]) & (hi >= LO_CUT[1])
    v = {k: x[pre] for k, x in v.items()}
    d = P1.derived(v)
    ok = np.isin(d["cell"], P1.ONIA) & (d["mu_lo"] >= STEPS[0]) & (d["mu_hi"] >= STEPS[1])
    return {k: x[ok] for k, x in v.items()}, d["cell"][ok]


def moments(x):
    n = x.size
    if n == 0:
        return 0, float("nan"), float("nan")
    m = float(x.mean())
    var = float(((x - m) ** 2).mean()) if n > 1 else float("nan")
    return n, m, var


def main():
    files = sorted(glob.glob(os.path.join(DATA, "hi_*.bin")))[:N_FILES]
    acc = {}
    nrows = 0
    for f in files:
        v, cell = one_file(f)
        nrows += int(cell.size)
        for c in np.unique(cell):
            k = str(int(c))
            sel = cell == c
            mm = v["m"][sel]
            fsr = v["n_fsr_gamma"][sel] > 0
            w = (mm >= WIN[0]) & (mm < WIN[1])
            co = np.abs(mm - POLE) < CORE
            r = acc.setdefault(k, {"m": [], "w": [], "core": [], "fsr": [], "mfsr": [], "mnofsr": [],
                                   "mo": [], "e": []})
            r["m"].append(mm)
            r["w"].append(mm[w])
            r["core"].append(mm[co])
            r["fsr"].append(int(fsr.sum()))
            r["mfsr"].append(mm[fsr])
            r["mnofsr"].append(mm[~fsr])
            r["mo"].append(v["m_onium"][sel])
            r["e"].append(v["e_fsr_gamma_sum"][sel])
    cells = {}
    for k, r in acc.items():
        mm = np.concatenate(r["m"])
        nw, mw, vw = moments(np.concatenate(r["w"]))
        nc, mc, _ = moments(np.concatenate(r["core"]))
        mf = np.concatenate(r["mfsr"])
        mn = np.concatenate(r["mnofsr"])
        nf, n, _ = moments(mn)
        cells[k] = {"n_pairs": int(mm.size), "n_window": nw, "mean_window": mw, "var_window": vw,
                    "n_core": nc, "mean_core": mc, "interval_MeV": 1e3 * (mc - mw),
                    "fsr_fraction": float(sum(r["fsr"]) / mm.size),
                    "mean_e_fsr_GeV": float(np.concatenate(r["e"]).mean()),
                    "mean_m_fsr": float(mf.mean()) if mf.size else float("nan"),
                    "mean_m_no_fsr": float(mn.mean()) if mn.size else float("nan"),
                    "fsr_shift_MeV": 1e3 * (float(mf.mean()) - float(mn.mean())) if mf.size and mn.size else float("nan")}
    res = {"files": len(files), "rows_selected": nrows, "window": list(WIN), "core": CORE, "pole": POLE,
           "steps": list(STEPS), "cells": cells, "predictions": {}}
    ref = json.load(open(os.path.join(HERE, "kcore.json"), encoding="utf-8"))
    mod = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))
    order = [str(r["cell"]) for r in ref["cells"]]
    d_iv = dict(zip(order, ref["splits"]["core_minus_wide_per_cell_MeV"]))
    for k in sorted(cells, key=int):
        g = cells[k]
        g["data_interval_MeV"] = d_iv.get(k)
        g["kernel_interval_MeV"] = mod["cells"].get(k, {}).get("core_minus_wide_model_MeV")
    cells_list = sorted(cells, key=int)
    res["predictions"] = {
        "P1": bool(all(0.3 <= 1e3 * (POLE - cells[k]["mean_window"]) <= 1.5 for k in cells_list)),
        "P2": bool(all(1.0 <= cells[k]["interval_MeV"] <= 3.0 for k in cells_list)),
        "P3": bool(all(2.0 <= -cells[k]["fsr_shift_MeV"] <= 8.0 for k in cells_list)
                   and all(0.20 <= cells[k]["fsr_fraction"] <= 0.60 for k in cells_list)),
        "P4": bool(sum(1 for k in cells_list
                       if (cells[k]["kernel_interval_MeV"] or 0) > cells[k]["interval_MeV"]) >= 6),
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("files", len(files), "rows", nrows)
    print("cell  nwin   mean_win   var_win1e-3  core  interval  fsr_frac  m_fsr-m_nofsr")
    for k in cells_list:
        g = cells[k]
        print("%-4s %7d  %.5f  %.4f  %5d  %6.2f  %.2f  %s" % (
            k, g["n_window"], g["mean_window"], 1e3 * g["var_window"], g["n_core"], g["interval_MeV"],
            g["fsr_fraction"], ("%.2f" % g["fsr_shift_MeV"])))
    print("predictions", res["predictions"])


if __name__ == "__main__":
    main()
