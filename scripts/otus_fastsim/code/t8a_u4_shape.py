# -*- coding: utf-8 -*-
"""U4 shape parameters (alpha, n) for the Crystal Ball from fsr_v2 unbiased samples.

Per the task book (U4.3): alpha and n are fixed globally per resonance and are
extracted from the *unbiased* fsr_v2 chain pushed through the B0 response and the
data acceptance, merged over the 12 onia cells; seed 20261107.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import WINDOWS, fit_free_crystal_ball
from otus_fastsim.closure.chains import run_b0_chain

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED = 20261107


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, choices=("jpsi", "psi2s", "ups1s"))
    ap.add_argument("--n-os", type=int, default=1)
    ap.add_argument("--input-npz", default=None,
                    help="override the fsr_v2 npz (e.g. a biased sample); weights are used as stored")
    ap.add_argument("--tag", default=None, help="suffix for the output files")
    args = ap.parse_args()
    t0 = time.time()

    path = args.input_npz or os.path.join(PROJECT, "work", "priors", "fsr_v2",
                                          "%s_fsr_v2.npz" % args.state)
    z = np.load(path)
    pt1 = z["a1_pt"].astype(np.float64)
    eta1 = z["a1_eta"].astype(np.float64)
    phi1 = z["a1_phi"].astype(np.float64)
    pt2 = z["a2_pt"].astype(np.float64)
    eta2 = z["a2_eta"].astype(np.float64)
    phi2 = z["a2_phi"].astype(np.float64)
    w = z["weight"].astype(np.float64)
    n_in = int(pt1.size)
    region = "ups" if args.state == "ups1s" else args.state

    rng = np.random.default_rng(SEED)
    accs = run_b0_chain(pt1, eta1, phi1, np.ones_like(pt1),
                        pt2, eta2, phi2, -np.ones_like(pt1),
                        w, n_os=args.n_os, rng=rng, regions=(region,))
    acc = accs[region]
    h = acc.histogram()
    s2 = acc.sumw2_histogram()
    cells = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("onia")]
    counts_full = h[cells].sum(axis=0)
    sumw2_full = s2[cells].sum(axis=0)
    # the joint Upsilon anchor fit uses region "ups"; the 1S shape extraction
    # fits the 1S-only window, hence the separate fit region key.
    fit_region = "ups1s" if args.state == "ups1s" else region
    if fit_region != region:
        # the accumulator histogram covers the joint window; slice the 1S window
        # (same bin width, edges aligned) for the shape fit
        lo_u, hi_u, bw_u = WINDOWS[region]
        lo_s, hi_s, bw_s = WINDOWS[fit_region]
        i0 = int(round((lo_s - lo_u) / bw_u))
        i1 = i0 + int(round((hi_s - lo_s) / bw_u))
        counts, sumw2 = counts_full[i0:i1], sumw2_full[i0:i1]
    else:
        counts, sumw2 = counts_full, sumw2_full
    res = fit_free_crystal_ball(counts, fit_region, sumw2=sumw2)
    lo, hi, bw = WINDOWS[fit_region]
    out = {
        "task": "T8a", "step": "U4_shape", "state": args.state, "region": region, "fit_region": fit_region,
        "source": {"path": path.replace("\\", "/"), "n_rows": n_in,
                   "weight_sum": float(w.sum()), "n_eff": float(w.sum() ** 2 / max(float((w * w).sum()), 1e-300))},
        "n_os": args.n_os, "rng_seed": SEED,
        "n_entries_in_window": int(counts.sum()),
        "window": [lo, hi], "bin_width": bw,
        "cells": ["%d_%d" % c for c in cellgrid.cells_for("onia")],
        "fit": {
            "alpha": float(res.params[3]), "n": float(res.params[4]),
            "sigma_GeV": float(res.params[2]), "mu_GeV": float(res.params[1]),
            "chi2_ndf": float(res.chi2_ndf), "converged": bool(res.converged),
            "at_bound": res.at_bound, "nll": float(res.nll),
            "names": list(res.names), "params": [float(v) for v in res.params],
            "errors": [float(v) for v in res.errors],
        },
        "wall_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.join(PROJECT, "verify", "T8a"), exist_ok=True)
    suffix = ("_%s" % args.tag) if args.tag else ""
    outpath = os.path.join(PROJECT, "verify", "T8a", "U4_shape_%s%s.json" % (args.state, suffix))
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    np.savez(os.path.join(PROJECT, "work", "anchors", "shape_%s%s.npz" % (args.state, suffix)),
             counts=counts, sumw2=sumw2,
             shape=np.array([res.params[3], res.params[4]]))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
