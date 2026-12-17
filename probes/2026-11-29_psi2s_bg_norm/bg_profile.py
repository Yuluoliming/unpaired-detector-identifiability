# -*- coding: utf-8 -*-
"""Dump the per-bin OS/SS profiles above the steps for the psi(2S) low-pT cells (figure input)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"))
import jpsi_weights as W1  # noqa: E402
import psi2s_weight as PS  # noqa: E402
EDGES = PS.EDGES
C = 0.5 * (EDGES[1:] + EDGES[:-1])
CELLS = (2, 7, 12, 17, 3, 8)
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OS = PS.load_regions("dimuon_pairs_v1")
    SS = PS.load_regions("dimuon_pairs_ss_v1")
    abo, abs_ = W1.above(OS), W1.above(SS)
    out = {"mass": [float(v) for v in C], "cells": {}}
    for cell in CELLS:
        so, ss = OS["cell"] == cell, SS["cell"] == cell
        os_st = np.histogram(OS["m"][abo & so], bins=EDGES)[0].astype(float)
        ss_st = np.histogram(SS["m"][abs_ & ss], bins=EDGES)[0].astype(float)
        os_h = np.histogram(OS["m"][so], bins=EDGES)[0].astype(float)
        ss_h = np.histogram(SS["m"][ss], bins=EDGES)[0].astype(float)
        out["cells"][str(cell)] = {"os_st": os_st.tolist(), "ss_st": ss_st.tolist(),
                                   "os_all": os_h.tolist(), "ss_all": ss_h.tolist(),
                                   "above_os": float(os_st.sum() / max(os_h.sum(), 1)),
                                   "above_ss": float(ss_st.sum() / max(ss_h.sum(), 1))}
        print("cell %2d: above/all OS %.3f SS %.3f ; ratio of ratios %.3f"
              % (cell, os_st.sum() / max(os_h.sum(), 1), ss_st.sum() / max(ss_h.sum(), 1),
                 (os_st.sum() / max(os_h.sum(), 1)) / max(ss_st.sum() / max(ss_h.sum(), 1), 1e-9)))
    with open(os.path.join(HERE, "bg_profile.json"), "w") as f:
        json.dump(out, f)
    print("wrote bg_profile.json")
if __name__ == "__main__":
    main()