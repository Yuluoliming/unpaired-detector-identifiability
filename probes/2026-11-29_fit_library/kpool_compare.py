# -*- coding: utf-8 -*-
"""Sandbox probe: are the cached J/psi model pool and the JPG2 gun pool the same kind of rows?

The fit library's kernel pass reads a pool of pairs and pushes each through the response kernel: the kernel takes
the generator-level (q, pt, eta, phi) of the two muons, smears them, and rebuilds the pair mass from the smeared
momenta.  A pool of detector-level (already reconstructed) rows would therefore be smeared twice.  The fit's
nominal J/psi pool is the cached model_hi_000_100 npz; the data-stage sample is JPG2 (the particle gun, written at
the generator level).  This probe compares the two samples through the same kernel, row for row in the same cells,
with unit weights, so that the comparison is about the rows and not about the weight recipe.

Predictions, written before running (2026-11-29, sandbox seeds; numbers not to be quoted):
 P1  the window mean mass of the two pools agrees within 1 MeV in every cell.
 P2  the window variance agrees within 10 percent in every cell.
 P3  the mean charge agrees within 0.02 in every cell.
If P1 to P3 fail in the direction of a wider cached pool, the cached rows are detector-level and the kernel pass
on them has been smearing twice; if they hold, the pool choice is a bookkeeping question.

usage: python -B kpool_compare.py [n_jpg2_files] [stride_old] [stride_new]
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kbackend as KB  # noqa: E402
import jpsi_weights as W1  # noqa: E402
import kv5 as KV  # noqa: E402

F = W1.F
P1 = F.P1
JPG2 = "D:/otus_program_data/JPG2"
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
WIN = (2.95, 3.25)


def pool_of(M, keep):
    """The pair pool the kernel reads: charges and the two muons' generator-level kinematics, concatenated."""
    cj = lambda a, b: np.concatenate([M[a][keep], M[b][keep]])
    return {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8), "pt": cj("pt1", "pt2").astype(np.float32),
            "gpt": cj("pt1", "pt2").astype(np.float64), "eta": cj("eta1", "eta2").astype(np.float32),
            "phi": cj("phi1", "phi2").astype(np.float32)}


def old_pool(limit=8000000):
    M = KV.load_model()
    ok = W1.above(M) & (M["mass"] >= WIN[0]) & (M["mass"] < WIN[1]) & np.isin(M["cell"], P1.ONIA)
    keep = np.flatnonzero(ok)[:limit]
    print("cached pool: rows %d, in window and above the steps %d, kept %d" % (M["mass"].size, int(ok.sum()), keep.size), flush=True)
    return pool_of(M, keep)


def jpg2_pool(n_files):
    out = {}
    files = sorted(glob.glob(os.path.join(JPG2, "hi_*.bin")))[:n_files]
    for p in files:
        a = np.fromfile(p, dtype=np.float32).reshape(-1, len(COLS)).astype(np.float64)
        v = {k: a[:, i] for i, k in enumerate(COLS)}
        v["q1"], v["q2"] = -v["q1"], -v["q2"]
        d = P1.derived(v)
        ok = (np.isin(d["cell"], P1.ONIA) & (v["m"] >= WIN[0]) & (v["m"] < WIN[1])
              & (d["mu_lo"] >= 8.0) & (d["mu_hi"] >= 13.0))
        for k, x in v.items():
            out.setdefault(k, []).append(x[ok])
        for k, x in d.items():
            out.setdefault(k, []).append(x[ok])
    M = {k: np.concatenate(x) for k, x in out.items()}
    M["mass"] = M["m"]
    print("JPG2 pool: rows %d" % M["mass"].size, flush=True)
    return M


def moments(pool, stride, tag):
    idx = np.arange(0, pool["n"], int(stride))
    w = np.ones(pool["n"], dtype=np.float64)
    sums, meta = KB.model_cell_sums("J", None, pool, w, idx=idx)
    mom = KB.moments(sums, "J")
    print("%s: %d pairs used" % (tag, meta["n_pairs_used"]), flush=True)
    return {int(c): {k: float(v) for k, v in mom[c].items()} for c in mom}


def main():
    t0 = time.time()
    n_files = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    s_old = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    s_new = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    o = old_pool()
    j = jpg2_pool(n_files)
    keep = np.flatnonzero(np.ones(j["mass"].size, dtype=bool))
    nj = pool_of(j, keep)
    mo = moments(o, s_old, "cached")
    mj = moments(nj, s_new, "JPG2")
    res = {"n_jpg2_files": n_files, "stride_cached": s_old, "stride_jpg2": s_new, "cells": {}}
    print("\ncell | cached mean var charge | JPG2 mean var charge | dmean MeV dvar/sd")
    for c in sorted(set(mo) & set(mj)):
        a, b = mo[c], mj[c]
        if a["n"] <= 0 or b["n"] <= 0:
            continue
        res["cells"][str(c)] = {"cached": a, "jpg2": b}
        print(" %3d | %.4f %.3e %+.4f | %.4f %.3e %+.4f | %+.3f %+.2f%%"
              % (c, a["mean"], a["var"], a["charge"], b["mean"], b["var"], b["charge"],
                 1000.0 * (a["mean"] - b["mean"]), 100.0 * (a["var"] / b["var"] - 1.0)))
    cs = sorted(int(k) for k in res["cells"])
    dm = [abs(1000.0 * (mo[c]["mean"] - mj[c]["mean"])) for c in cs]
    dv = [abs(mo[c]["var"] / mj[c]["var"] - 1.0) for c in cs]
    dc = [abs(mo[c]["charge"] - mj[c]["charge"]) for c in cs]
    res["predictions"] = {"P1_max_abs_dmean_MeV": float(max(dm)), "P1_passed": bool(max(dm) <= 1.0),
                          "P2_max_abs_relative_dvar": float(max(dv)), "P2_passed": bool(max(dv) <= 0.10),
                          "P3_max_abs_dcharge": float(max(dc)), "P3_passed": bool(max(dc) <= 0.02)}
    with open(os.path.join(HERE, "kpool_compare.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\npredictions: %s" % json.dumps(res["predictions"]))
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
