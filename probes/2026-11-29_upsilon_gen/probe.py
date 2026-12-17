# -*- coding: utf-8 -*-
"""Upsilon(1S) particle gun, formal sample: what was stored and what is usable (2026-11-29).

Reads the 250 binary files of the formal run and prints the totals a sample is sized by: stored rows,
the reconstructed mass peak, rows inside the Upsilon(1S) window of the resonance table, rows in the
onia grid and inside the window, and rows above the trigger steps (soft muon >= 8, hard >= 13 GeV).
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = r"D:\otus_program_data\UPS1S"
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
WIN = (9.2103, 9.7103)
M_PDG = 9.4603
ONIA = tuple(sorted(G.cell_index(a, b) for a, b in G.cells_for("onia")))


def main():
    paths = sorted(glob.glob(os.path.join(FOLDER, "*.bin")))
    paths.sort(key=lambda p: (0 if os.path.basename(p).startswith("lo") else 1, p))
    tot = {"stored": 0, "in_window": 0, "in_onia": 0, "onia_window": 0, "window_steps": 0,
           "above_steps": 0, "n_gamma": 0.0}
    per_cell = {int(c): 0 for c in ONIA}
    per_cell_steps = {int(c): 0 for c in ONIA}
    msum = 0.0
    m2sum = 0.0
    n3 = 0
    n_low = 0
    n_hi = 0
    for path in paths:
        a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
        v = {c: a[:, i] for i, c in enumerate(COLS)}
        g = G.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
        cell = g["cell"]
        inonia = np.isin(cell, ONIA)
        win = (v["m"] >= WIN[0]) & (v["m"] < WIN[1])
        mu_lo = np.minimum(v["pt1"], v["pt2"])
        mu_hi = np.maximum(v["pt1"], v["pt2"])
        steps = (mu_lo >= 8.0) & (mu_hi >= 13.0)
        m = v["m"]
        tot["stored"] += int(m.size)
        tot["in_window"] += int(win.sum())
        tot["in_onia"] += int(inonia.sum())
        tot["onia_window"] += int((inonia & win).sum())
        tot["window_steps"] += int((win & steps).sum())
        tot["above_steps"] += int(steps.sum())
        tot["n_gamma"] += float(v["n_fsr_gamma"].sum())
        for c in ONIA:
            per_cell[int(c)] += int(((cell == c) & win).sum())
            per_cell_steps[int(c)] += int(((cell == c) & win & steps).sum())
        msum += float(m.sum())
        m2sum += float((m * m).sum())
        n3 += int((np.abs(m - M_PDG) < 0.003).sum())
        if os.path.basename(path).startswith("lo"):
            n_low += 1
        else:
            n_hi += 1
    nev = n_low * 1000000 + n_hi * 1000000
    out = {
        "files": len(paths), "files_low_pt": n_low, "files_high_pt": n_hi, "events": nev,
        "window": list(WIN), "onia_cells": [int(c) for c in ONIA],
        "stored": tot["stored"], "stored_share": tot["stored"] / nev,
        "in_window": tot["in_window"], "window_share_of_stored": tot["in_window"] / tot["stored"],
        "in_onia": tot["in_onia"], "onia_window": tot["onia_window"],
        "onia_window_share_of_stored": tot["onia_window"] / tot["stored"],
        "window_and_steps": tot["window_steps"], "above_steps": tot["above_steps"],
        "share_stored_above_steps": tot["above_steps"] / tot["stored"],
        "mass": {"mean": msum / tot["stored"],
                 "sd": float(np.sqrt(max(m2sum / tot["stored"] - (msum / tot["stored"]) ** 2, 0.0))),
                 "within_3MeV_of_pdg_share": n3 / tot["stored"],
                 "mean_minus_pdg_MeV": 1000.0 * (msum / tot["stored"] - M_PDG)},
        "with_a_photon_share": tot["n_gamma"] / nev,
        "per_cell_window": per_cell, "per_cell_window_steps": per_cell_steps,
        "per_cell_window_min": int(min(per_cell.values())),
        "per_cell_window_max": int(max(per_cell.values())),
        "per_million_events_onia_window": tot["onia_window"] / (nev / 1e6),
    }
    with open(os.path.join(HERE, "upsilon_sample.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
