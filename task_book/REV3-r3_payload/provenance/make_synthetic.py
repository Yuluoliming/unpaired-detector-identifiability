# -*- coding: utf-8 -*-
"""Synthetic input for the known-answer check of the REV3 recomputation.

Takes the seven real input files, keeps a few regions, and scrambles every array with fixed random factors, so
that the layout and the orders of magnitude are those of the real files while no reading computed from the
synthetic set equals a reading of FSH1 or FSH2.  Usage: make_synthetic.py <project root> <output folder>.
The output folder gets the same relative layout as the project root for the seven files."""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
root, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(20261121)
KEEP = {"Z": [4, 9, 19], "J": [1, 7, 12, 18], "Y": [1, 7, 12, 18]}
FPAR = np.exp(rng.uniform(-0.7, 0.7, 24))          # one factor per parameter, shared by all blocks
AMP_DEV = {"Z": 1.3, "J": 0.8, "Y": 1.0}           # how loud the jackknife deviations are


def rounded(a):
    """Nine significant digits; NaN stays NaN."""
    a = np.asarray(a, dtype=np.float64)
    flat = [float("{:.9g}".format(x)) if np.isfinite(x) else float("nan") for x in a.ravel()]
    return np.array(flat).reshape(a.shape).tolist()


def scramble(src, res, sel, per):
    """One binning: keep the bins of the selected regions and scramble."""
    idx = np.concatenate([np.arange(c * per, (c + 1) * per) for c in sel])
    nb = idx.size
    jac = np.array(src["jac"], float)[idx]
    dev = np.array(src["jac_dev"], float)[:, idx]
    cov = np.array(src["cov_pair"], float)[idx]
    st = np.array(src["stats"], float)[idx]
    wb = np.array(src["weight_bin"], float)[idx]
    jac = jac * np.exp(rng.uniform(-0.3, 0.3, nb))[:, None, None] * FPAR
    dev = dev * rng.uniform(0.6, 1.6, 16)[:, None, None, None] * FPAR * AMP_DEV[res]
    cov = cov * np.exp(rng.uniform(-0.3, 0.3, nb))[:, None, None]
    st = st.copy()
    st[:, 1] *= np.exp(rng.uniform(-0.1, 0.1, nb))
    st[:, 2] += rng.normal(0.0, 1.0, nb) * 0.2 * np.nanstd(st[:, 2])
    wb = wb * rng.uniform(0.5, 1.5, nb)
    return {"weight_bin": wb, "stats": st, "cov_pair": cov, "jac": jac, "jac_dev": dev}


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
    print("{:>10d} bytes  {}".format(os.path.getsize(path), os.path.relpath(path, out)))


def block_file(rel, split_layout):
    d = json.load(open(os.path.join(root, rel), encoding="utf-8"))
    res = d["res"]
    cells = [int(c) for c in d["cells"]]
    sel = [cells.index(c) for c in KEEP[res]]
    o = {"res": res, "cells": KEEP[res], "n_rep": 16, "synthetic": True,
         "weight_cell_range": rounded(np.array(d["weight_cell_range"], float)[sel] * rng.uniform(0.8, 1.2, len(sel)))}
    if not split_layout:
        b = scramble(d, res, sel, len(d["weight_bin"]) // len(cells))
        if res == "Z":
            b["jac_dev"][5, 7] = np.nan                    # a bin that must be dropped: one replica is not finite
        if res == "J":
            b["cov_pair"][20] = np.nan                     # a bin that must be dropped: its covariance is not finite
        o.update({k: rounded(v) for k, v in b.items()})
    else:
        o["n_cls"] = d["n_cls"]
        m = scramble(d["bins"]["merged"], res, sel, len(d["bins"]["merged"]["weight_bin"]) // len(cells))
        if d["n_cls"] == 1:
            s = m
        else:
            s = scramble(d["bins"]["split"], res, sel, len(d["bins"]["split"]["weight_bin"]) // len(cells))
        o["bins"] = {"merged": {k: rounded(v) for k, v in m.items()}, "split": {k: rounded(v) for k, v in s.items()}}
    dump(os.path.join(out, rel), o)


block_file(os.path.join("studies", "FSH1", "S2_Z.json"), False)
block_file(os.path.join("studies", "FSH1", "S2_J.json"), False)
block_file(os.path.join("studies", "FSH1", "S2_Y.json"), False)
block_file(os.path.join("studies", "FSH2", "S2_Z.json"), True)
block_file(os.path.join("studies", "FSH2", "S2_J.json"), True)

nz = json.load(open(os.path.join(root, "_audit", "FND5p", "S2_z.json"), encoding="utf-8"))["data"]["cell_class_counts"]
oz = {}
for c in KEEP["Z"]:
    n2 = int(nz[str(c)]["N2"] * rng.uniform(0.3, 0.6))
    oz[str(c)] = {"all": int(n2 * rng.uniform(1.2, 1.5)), "N2": n2}
dump(os.path.join(out, "_audit", "FND5p", "S2_z.json"), {"synthetic": True, "data": {"cell_class_counts": oz}})

nj = json.load(open(os.path.join(root, "_audit", "FND5p", "S3_jpsi.json"), encoding="utf-8"))["central"]
oj = {}
for c in KEEP["J"]:
    e = {}
    for cls, lo, hi in (("N2", 0.5, 1.5), ("all", 0.6, 1.4)):
        e[cls] = {"sig": float("{:.9g}".format(nj[str(c)][cls]["sig"] * rng.uniform(lo, hi))),
                  "bs": float("{:.9g}".format(nj[str(c)][cls]["bs"] * rng.uniform(0.5, 2.0)))}
    oj[str(c)] = e
oj["18"]["N2"]["sig"] = 1500.0                              # a region where most bins fall below 100 expected pairs
oj["18"]["all"]["sig"] = 4200.0
oj["merged12"] = {cls: {"sig": sum(oj[str(c)][cls]["sig"] for c in KEEP["J"]), "bs": 0.2} for cls in ("N2", "all")}
dump(os.path.join(out, "_audit", "FND5p", "S3_jpsi.json"), {"synthetic": True, "central": oj})
