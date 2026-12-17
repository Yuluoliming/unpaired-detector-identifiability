# -*- coding: utf-8 -*-
"""T8a-r V2: simulation-side mass histogram for the free Crystal Ball fit.

Path (identical to T8a U4): fsr_v2 biased sample (post-radiation generator
muons a1/a2, event weight) -> one B0 copy per event -> two-muon acceptance
(pT > 3.5, |eta| < 2.4) -> merge the 12 D48 onia cells -> weighted mass
histogram + per-bin sum(w^2).

The histogram is written to work/v2_tmp/v2_shape_<state>.npz and fitted later
(code/t8a_r_v2_fit.py) once the Lead confirms the V4 Pearson estimator in
repo/src/otus_fastsim/anchors/fit.py.  Seed: the task book does not fix one for
V2, so R7' default 20261108 is used (T8a U4 used 20261107).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))

from otus_fastsim.anchors import cells as cellgrid  # noqa: E402
from otus_fastsim.closure.chains import run_b0_chain  # noqa: E402

SEED = 20261108
FSRDIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
OUTDIR = os.path.join(ROOT, "work", "v2_tmp")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, choices=("jpsi", "psi2s"))
    ap.add_argument("--n-os", type=int, default=1)
    ap.add_argument("--input-npz", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    region = args.state
    t0 = time.time()
    path = args.input_npz or os.path.join(FSRDIR, "%s_bias_fsr_v2.npz" % args.state)
    with np.load(path, allow_pickle=False) as z:
        pt1 = np.asarray(z["a1_pt"], dtype=np.float64)
        eta1 = np.asarray(z["a1_eta"], dtype=np.float64)
        phi1 = np.asarray(z["a1_phi"], dtype=np.float64)
        pt2 = np.asarray(z["a2_pt"], dtype=np.float64)
        eta2 = np.asarray(z["a2_eta"], dtype=np.float64)
        phi2 = np.asarray(z["a2_phi"], dtype=np.float64)
        w = np.asarray(z["weight"], dtype=np.float64)
        onia_pt = np.asarray(z["onia_pt"], dtype=np.float64)
    n_in = int(pt1.size)
    print("state=%s file=%s n=%d sumw=%.4g" % (args.state, os.path.basename(path), n_in, w.sum()), flush=True)

    rng = np.random.default_rng(SEED)
    accs = run_b0_chain(
        pt1, eta1, phi1, np.ones_like(pt1),
        pt2, eta2, phi2, -np.ones_like(pt1),
        w, n_os=args.n_os, rng=rng, regions=(region,))
    acc = accs[region]
    h = acc.histogram()
    s2 = acc.sumw2_histogram()
    cells = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("onia")]
    counts = h[cells].sum(axis=0)
    sumw2 = s2[cells].sum(axis=0)
    sumw = float(counts.sum())
    neff = float(sumw ** 2 / max(float(sumw2.sum()), 1e-300))
    # per-cell N_eff over the 12 cells (acceptance+window entries only)
    per_cell_neff = []
    for c in cells:
        sw = float(h[c].sum())
        sw2 = float(s2[c].sum())
        per_cell_neff.append(dict(cell=int(c), sumw=sw, sumw2=sw2,
                                  n_eff=float(sw ** 2 / sw2) if sw2 > 0 else 0.0))
    out = dict(
        task="T8a-r V2", state=args.state, region=region,
        source=dict(path=os.path.relpath(path, ROOT).replace(os.sep, "/"),
                    n_rows=n_in, sumw=float(w.sum()),
                    n_eff_in=float(w.sum() ** 2 / max(float((w * w).sum()), 1e-300))),
        n_os=args.n_os, rng_seed=SEED,
        seed_note="task book V2 fixes no seed; R7' default 20261108 (T8a U4 used 20261107)",
        window=list(map(float, acc.edges[[0, -1]])), bin_width=float(np.diff(acc.edges)[0]),
        n_bins=int(counts.size),
        cells=["%d_%d" % c for c in cellgrid.cells_for("onia")],
        n_accepted_within_window=float(np.sum(h[cells])),
        sumw_within_window=sumw,
        sumw2_within_window=float(sumw2.sum()),
        n_eff_within_window=neff,
        n_eff_target=2000.0,
        n_eff_pass=bool(neff >= 2000.0),
        per_cell_neff=per_cell_neff,
        onia_pt_bins=[int(np.count_nonzero((onia_pt >= lo) & (onia_pt < hi))) for lo, hi in
                      ((0.0, 8.0), (8.0, 15.0), (15.0, np.inf))],
        wall_s=round(time.time() - t0, 2),
    )
    os.makedirs(OUTDIR, exist_ok=True)
    suffix = ("_%s" % args.tag) if args.tag else ""
    outnpz = os.path.join(OUTDIR, "v2_shape_%s%s.npz" % (args.state, suffix))
    np.savez_compressed(outnpz, counts=counts, sumw2=sumw2, edges=acc.edges,
                        cells=np.asarray(cells), n_eff=np.array([neff]))
    out["npz"] = os.path.relpath(outnpz, ROOT).replace(os.sep, "/")
    outpath = os.path.join(OUTDIR, "v2_shape_%s%s.json" % (args.state, suffix))
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in ("state", "n_eff_within_window", "n_eff_pass",
                                         "sumw_within_window", "wall_s")}), flush=True)
    print("wrote", outpath, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
