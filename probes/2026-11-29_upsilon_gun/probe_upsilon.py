# -*- coding: utf-8 -*-
"""Probe (2026-11-29), not a formal run: the Upsilon(1S) particle gun.

Reads the binary made by upsilon_gun.cc and prints what a formal sample has to be sized from: the sampled
onium mass against the PDG pole, the reconstructed-mass shape (truth level, so FSR is the only mover), the
stored share, the photon share, and the pairs per cell of the onia grid.  The mass window of the Upsilon is
not decided (8.3 leaves it to Ziqing: three lines with a model sample, or the four low-pT cells), so this
probe reports the shape with the same +-0.120 GeV convention the other two tables use and says so.

usage: python probe_upsilon.py 20000 smoke/up_73760002.bin [more bins]
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
POLE = 9.4603
HALF = 0.120
WIN = (POLE - HALF, POLE + HALF)
ONIA = tuple(sorted(G.cell_index(a, b) for a, b in G.cells_for("onia")))


def read(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
    return {c: a[:, i] for i, c in enumerate(COLS)}


def analyse(nev, path):
    v = read(path)
    g = G.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
    cell = g["cell"]
    inonia = np.isin(cell, ONIA)
    win = (v["m"] >= WIN[0]) & (v["m"] < WIN[1])
    mu_lo = np.minimum(v["pt1"], v["pt2"])
    mu_hi = np.maximum(v["pt1"], v["pt2"])
    steps = (mu_lo >= 8.0) & (mu_hi >= 13.0)
    m = v["m"]
    per_cell = {int(c): int(((cell == c) & win).sum()) for c in ONIA}
    per_cell_steps = {int(c): int(((cell == c) & win & steps).sum()) for c in ONIA}
    return {
        "path": os.path.basename(path),
        "stored": int(m.size),
        "stored_share": float(m.size / nev),
        "in_window": int(win.sum()),
        "window_convention": [WIN[0], WIN[1]],
        "window_share_of_stored": float(win.mean()),
        "in_onia_cells": int(inonia.sum()),
        "in_onia_cells_and_window": int((inonia & win).sum()),
        "window_and_steps": int((win & steps).sum()),
        "share_stored_above_steps": float(steps.mean()),
        "mass": {"mean": float(m.mean()), "sd": float(m.std()), "median": float(np.median(m)),
                 "q01": float(np.quantile(m, 0.01)), "q99": float(np.quantile(m, 0.99)),
                 "min": float(m.min()), "max": float(m.max()),
                 "within_3MeV_of_pdg": float((np.abs(m - POLE) < 0.003).mean()),
                 "mean_minus_pdg_MeV": float(1000.0 * (m.mean() - POLE)),
                 "median_minus_pdg_MeV": float(1000.0 * (np.median(m) - POLE)),
                 "sd_MeV": float(1000.0 * m.std())},
        "m_onium": {"mean": float(v["m_onium"].mean()), "sd_MeV": float(1000.0 * v["m_onium"].std()),
                    "min": float(v["m_onium"].min()), "max": float(v["m_onium"].max())},
        "with_a_photon_share": float((v["n_fsr_gamma"] > 0).mean()),
        "gammas_per_event": float(v["n_fsr_gamma"].sum() / nev),
        "per_cell_window": per_cell,
        "per_cell_window_steps": per_cell_steps,
        "per_cell_window_min": int(min(per_cell.values())),
        "per_cell_window_max": int(max(per_cell.values())),
    }


def main(argv):
    nev = int(argv[0])
    out = {"events": nev, "pole": POLE, "files": {}}
    for path in argv[1:]:
        rep = analyse(nev, path)
        out["files"][rep["path"]] = rep
        print(json.dumps(rep, indent=1))
    ks = list(out["files"])
    if ks:
        mm = [out["files"][k]["mass"]["mean_minus_pdg_MeV"] for k in ks]
        out["summary"] = {
            "m_onium_mean": [out["files"][k]["m_onium"]["mean"] for k in ks],
            "mass_median_minus_pdg_MeV": [out["files"][k]["mass"]["median_minus_pdg_MeV"] for k in ks],
            "mass_mean_minus_pdg_MeV": mm,
            "within_3MeV": [out["files"][k]["mass"]["within_3MeV_of_pdg"] for k in ks],
            "stored_share": [out["files"][k]["stored_share"] for k in ks],
            "in_onia_cells_and_window": [out["files"][k]["in_onia_cells_and_window"] for k in ks],
            "with_a_photon_share": [out["files"][k]["with_a_photon_share"] for k in ks],
        }
        print(json.dumps(out["summary"], indent=1))
    with open(os.path.join(HERE, "probe.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])