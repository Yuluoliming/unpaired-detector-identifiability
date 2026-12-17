# -*- coding: utf-8 -*-
"""Upsilon(2S) and Upsilon(3S) particle-gun samples: what was stored and what is usable (2026-12-01).

Same readings as upsilon_gen/probe.py for the 1S sample, with the folder, the window (pole +- 0.25 GeV,
the convention of the 1S resonance table) and the pole set per state.  Prints and writes one json per
state: upsilon2s_sample.json, upsilon3s_sample.json.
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
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
ONIA = tuple(sorted(G.cell_index(a, b) for a, b in G.cells_for("onia")))
STATES = {
    "2S": {"folder": r"D:\otus_program_data\UPS2S", "pole": 10.02326,
           "out": "upsilon2s_sample.json", "events": 250000000},
    "3S": {"folder": r"D:\otus_program_data\UPS3S", "pole": 10.3552,
           "out": "upsilon3s_sample.json", "events": 250000000},
}


def read_state(tag, cfg):
    half = 0.25
    lo, hi = cfg["pole"] - half, cfg["pole"] + half
    paths = sorted(glob.glob(os.path.join(cfg["folder"], "*.bin")))
    paths.sort(key=lambda p: (0 if os.path.basename(p).startswith("lo") else 1, p))
    tot = {"stored": 0, "in_window": 0, "in_onia": 0, "onia_window": 0, "window_steps": 0,
           "above_steps": 0, "n_gamma": 0.0}
    per_cell = {int(c): 0 for c in ONIA}
    per_cell_steps = {int(c): 0 for c in ONIA}
    msum = m2sum = 0.0
    n3 = 0
    n_low = n_hi = 0
    for path in paths:
        a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
        v = {c: a[:, i] for i, c in enumerate(COLS)}
        cell = G.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"]
        inonia = np.isin(cell, ONIA)
        m = v["m"]
        win = (m >= lo) & (m < hi)
        mu_lo = np.minimum(v["pt1"], v["pt2"])
        mu_hi = np.maximum(v["pt1"], v["pt2"])
        steps = (mu_lo >= 8.0) & (mu_hi >= 13.0)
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
        n3 += int((np.abs(m - cfg["pole"]) < 0.003).sum())
        if os.path.basename(path).startswith("lo"):
            n_low += 1
        else:
            n_hi += 1
    nev = (n_low + n_hi) * 1000000
    mean = msum / tot["stored"]
    out = {
        "state": tag, "files": len(paths), "files_low_pt": n_low, "files_high_pt": n_hi,
        "events": nev, "window": [lo, hi], "window_half_width": half, "pole_pdg": cfg["pole"],
        "onia_cells": [int(c) for c in ONIA],
        "stored": tot["stored"], "stored_share": tot["stored"] / nev,
        "in_window": tot["in_window"], "window_share_of_stored": tot["in_window"] / tot["stored"],
        "in_onia": tot["in_onia"], "onia_window": tot["onia_window"],
        "onia_window_share_of_stored": tot["onia_window"] / tot["stored"],
        "window_and_steps": tot["window_steps"], "above_steps": tot["above_steps"],
        "share_stored_above_steps": tot["above_steps"] / tot["stored"],
        "mass": {"mean": mean,
                 "sd": float(np.sqrt(max(m2sum / tot["stored"] - mean * mean, 0.0))),
                 "within_3MeV_of_pdg_share": n3 / tot["stored"],
                 "mean_minus_pdg_MeV": 1000.0 * (mean - cfg["pole"])},
        "with_a_photon_share": tot["n_gamma"] / nev,
        "per_cell_window": per_cell, "per_cell_window_steps": per_cell_steps,
        "per_cell_window_min": int(min(per_cell.values())),
        "per_cell_window_max": int(max(per_cell.values())),
        "per_million_events_onia_window": tot["onia_window"] / (nev / 1e6),
    }
    with open(os.path.join(HERE, cfg["out"]), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("state", "files", "events", "stored", "in_window",
                                           "window_and_steps", "above_steps", "mass")}, indent=1))
    return out


def main():
    tags = sys.argv[1:] or ["2S", "3S"]
    for tag in tags:
        read_state(tag, STATES[tag])


if __name__ == "__main__":
    main()