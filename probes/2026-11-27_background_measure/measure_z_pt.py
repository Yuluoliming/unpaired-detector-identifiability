# -*- coding: utf-8 -*-
"""Probe by the author, follow-up of measure.py (numbers cannot be quoted).

The first pass found same-sign over opposite-sign of 1.4 percent in the Z window, 4.2 percent in cell 13.
Question here: how does that ratio, and the number of opposite-sign pairs, change when the softer muon of the
pair is required to have a higher pT?  Z window [81, 101), exactly two muons, the six Z cells.

Written before the data were read for this (2026-11-27): with the softer muon above 20 GeV the ratio falls
below 0.003 in the six cells together, and fewer than 15 percent of the opposite-sign pairs are lost.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SETS = {"opposite": os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1"),
        "same": os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_ss_v1")}
ZCELLS = (4, 8, 9, 13, 14, 19)
CUTS = (3.5, 10.0, 15.0, 20.0, 25.0, 30.0)

out = {}
for tag, folder in SETS.items():
    cnt = np.zeros((len(ZCELLS), len(CUTS)), dtype=np.int64)
    for p in sorted(glob.glob(os.path.join(folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            pre = (np.asarray(d["nMuon"]) == 2) & (m >= 81.0) & (m < 101.0)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"], dtype=np.int64)
        soft = np.minimum(v["pt1"], v["pt2"])
        for i, c in enumerate(ZCELLS):
            s = soft[cell == c]
            cnt[i] += np.array([(s > cut).sum() for cut in CUTS])
    out[tag] = cnt
print("softer muon above:        " + "  ".join("{:>9}".format(c) for c in CUTS))
rows = [(str(c), i) for i, c in enumerate(ZCELLS)] + [("all6", None)]
rep = {"cuts": list(CUTS), "cells": {}}
for key, i in rows:
    o = out["opposite"].sum(axis=0) if i is None else out["opposite"][i]
    s = out["same"].sum(axis=0) if i is None else out["same"][i]
    rep["cells"][key] = {"opposite": o.tolist(), "same": s.tolist()}
    print("{:>5} same/opposite       ".format(key) + "  ".join("{:>9.5f}".format(a / b) for a, b in zip(s, o)))
    print("{:>5} opposite kept        ".format(key) + "  ".join("{:>9.4f}".format(b / o[0]) for b in o))
with open(os.path.join(HERE, "z_soft_muon.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(rep, fh, indent=1)
