# -*- coding: utf-8 -*-
"""Probe (2026-11-29), not a formal run: the psi(2S) particle gun of the JPG2 recipe.

Reads the binary made by psi2s_gun.cc and prints what a formal sample has to be sized from: the stored
share, the reconstructed mass peak, the share inside the psi(2S) window of the resonance table, and the
pairs per cell (onia grid, twelve cells) and per million generated events.

usage: python probe.py <events> <file> [<file> ...]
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
WIN = (3.5661, 3.8061)
ONIA = tuple(sorted(G.cell_index(a, b) for a, b in G.cells_for("onia")))
M_PDG = 3.6861


def read(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
    return {c: a[:, i] for i, c in enumerate(COLS)}


def main(argv):
    nev = int(argv[0])
    out = {"events": nev, "files": {}}
    for path in argv[1:]:
        v = read(path)
        g = G.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
        cell = g["cell"]
        inonia = np.isin(cell, ONIA)
        win = (v["m"] >= WIN[0]) & (v["m"] < WIN[1])
        mu_lo = np.minimum(v["pt1"], v["pt2"])
        mu_hi = np.maximum(v["pt1"], v["pt2"])
        steps = (mu_lo >= 8.0) & (mu_hi >= 13.0)
        per_cell = {int(c): int(((cell == c) & win).sum()) for c in ONIA}
        per_cell_steps = {int(c): int(((cell == c) & win & steps).sum()) for c in ONIA}
        m = v["m"]
        rep = {
            "path": os.path.basename(path),
            "stored": int(m.size),
            "stored_share": float(m.size / nev),
            "per_million_events_stored": float(m.size / nev * 1e6),
            "in_window": int(win.sum()),
            "window_share_of_stored": float(win.mean()),
            "in_onia_cells": int(inonia.sum()),
            "in_onia_cells_and_window": int((inonia & win).sum()),
            "per_million_events_onia_window": float((inonia & win).sum() / nev * 1e6),
            "window_and_steps": int((win & steps).sum()),
            "share_stored_above_steps": float(steps.mean()),
            "mass": {"mean": float(m.mean()), "sd": float(m.std()), "median": float(np.median(m)),
                     "q01": float(np.quantile(m, 0.01)), "q99": float(np.quantile(m, 0.99)),
                     "within_3MeV_of_pdg": float((np.abs(m - M_PDG) < 0.003).mean()),
                     "mean_minus_pdg_MeV": float(1000.0 * (m.mean() - M_PDG)),
                     "sd_MeV": float(1000.0 * m.std())},
            "m_onium": {"mean": float(v["m_onium"].mean()), "sd": float(v["m_onium"].std())},
            "with_a_photon_share": float((v["n_fsr_gamma"] > 0).mean()),
            "gammas_per_event": float(v["n_fsr_gamma"].sum() / nev),
            "per_cell_window": per_cell,
            "per_cell_window_steps": per_cell_steps,
            "per_cell_window_min": int(min(per_cell.values())),
            "per_cell_window_max": int(max(per_cell.values())),
        }
        out["files"][os.path.basename(path)] = rep
        print(json.dumps(rep, indent=1))
    with open(os.path.join(HERE, "probe.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
