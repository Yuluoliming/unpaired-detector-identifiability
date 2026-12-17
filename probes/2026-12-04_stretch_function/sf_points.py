# -*- coding: utf-8 -*-
"""The stretch function: the model's spectra at a list of points, one streaming pass (probe; GPU).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
A point is a table of ln slopes (sf_par.py) and a twelve-parameter vector (its kappa, c, s are set to 0 by the engine).
Input  SF_IN   json {"w2_for": name, "points": {name: {"lam": [...], "theta": [...]}}}
Output SF_OUT  npz: names; Z_<name> (6 cells, 60 bins, 3 sums of w, w x, w x^2), J_<name> (8 cells, 95 bins, 3);
               Z_w2, J_w2: the sum of w^2 per cell and bin of the point w2_for; Z_pop, J_pop: weighted muon
               populations per z interval (edges 0, 1, 2, 3.5, 6, 10) and side of that point; J_edges; wall times.
SF_NBLOCKS (optional) limits the J/psi pass to the first blocks (smoke); SF_ONLY = Z or J runs one resonance.
All points see the same pools, seeds and kernel draws (common random numbers), so differences between points are
free of sampling noise.
usage: SF_IN=... SF_OUT=... python -B sf_points.py     (no command-line arguments: the engines read sys.argv)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sf_core as C  # noqa: E402


def main():
    spec = json.load(open(os.environ["SF_IN"], encoding="utf-8"))
    out = os.environ["SF_OUT"]
    nblocks = int(os.environ.get("SF_NBLOCKS", "0")) or None
    only = os.environ.get("SF_ONLY", "")
    pts = {k: (np.array(v["lam"], dtype=np.float64), np.array(v["theta"], dtype=np.float64)) for k, v in spec["points"].items()}
    w2 = spec["w2_for"]
    assert w2 in pts, w2
    keep = {"names": np.array(list(pts)), "knots": np.array(C.KNOTS), "nodes": np.array(C.NODES), "zcount": np.array(C.ZCOUNT)}
    t0 = time.time()
    C.tl("%d points, w2 of '%s', knots %s, nodes %s" % (len(pts), w2, C.KNOTS, C.NODES))
    if only in ("", "Z"):
        hz, w2z, popz, cells = C.z_pass(pts, w2_for=w2, count=True)
        keep.update({"Z_" + k: v for k, v in hz.items()})
        keep.update({"Z_w2": w2z, "Z_pop": popz, "Z_cells": np.array(cells), "Z_wall": time.time() - t0})
        C.tl("Z pass done, %.0f s" % (time.time() - t0))
    t1 = time.time()
    if only in ("", "J"):
        hj, w2j, popj, edges = C.j_pass(pts, w2_for=w2, count=True, nblocks=nblocks)
        keep.update({"J_" + k: v for k, v in hj.items()})
        keep.update({"J_w2": w2j, "J_pop": popj, "J_edges": edges, "J_wall": time.time() - t1, "J_nblocks": -1 if nblocks is None else nblocks})
        C.tl("J/psi pass done, %.0f s" % (time.time() - t1))
    np.savez(out, **keep)
    C.tl("written %s, %.0f s in all" % (out, time.time() - t0))


if __name__ == "__main__":
    main()
