"""The model's window moments with the fifth-version weights, on the same pool, same draws as the old ones.

The fifth version differs from the fourth in the data's signal only; the weight function is the base spectrum
(fourth version: (pt_pre/30)^4 times the fitted ln S interpolated in |y|) times the tables T1 and T2 rebuilt on the
new signal extraction.  jpsi_weight_recipe_v5.npz stores the spectrum par, the |y| nodes, T1 and T2, so the weights
can be evaluated on the model rows without touching the data side.

Known answers written before the run: (1) the old weights rebuilt here from jpsi_weight_recipe.npz must equal the
pool weights bg_layer.pools() hands to the kernel, to round-off; (2) at the same stride and seed, the old-weight
window moments must reproduce jpsi_wt_sens.json's "old" cells exactly.

Usage: python kv5.py [stride]   (GPU).  Writes kv5_shift.json.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import jpsi_weight as JW
import jpsi_weights as W1
import jpsi_weights_v2 as V2
import jpsi_weights_v4 as V4
import bg_layer as BL
import kbackend as KB

stride = int(sys.argv[1]) if len(sys.argv) > 1 else 200
CACHE = "D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz"


def load_model():
    with np.load(CACHE) as zc:
        M = {k: zc[k] for k in zc.files}
    return M


def weights_old(M):
    rec = JW.load_recipe(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe.npz"))
    return JW.weight(rec, M["pt_pre"].astype(np.float64), M["absy_pre"].astype(np.float64),
                     M["mu_lo"].astype(np.float64), M["mu_hi"].astype(np.float64), M["absy"].astype(np.float64))


def weights_v5(M, recipe):
    m8 = W1.above(M)
    b = (M["pt_pre"].astype(np.float64) / float(recipe["base_pt"])) ** float(recipe["base_power"])
    w0 = np.zeros(M["mass"].size)
    sub = {k: M[k][m8] for k in ("pt_pre", "absy_pre")}
    w0[m8] = V4.s_rows(sub, b[m8], {"par": recipe["par"]}, recipe["y_nodes"].astype(np.float64))
    i1, _ = W1.P2.index_nd(M, W1.F.S3)
    i2 = V2.idx2(M)
    w = w0 * recipe["T1"][i1] * recipe["T2"][i2]
    w[~m8] = 0.0
    return w


def main():
    M = load_model()
    w_old = weights_old(M)
    rec5 = np.load(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz"))
    w5 = weights_v5(M, rec5)
    print("rows %d ; above steps %d ; w_old > 0 %d ; w5 > 0 %d" % (M["mass"].size, int(W1.above(M).sum()),
                                                                   int((w_old > 0).sum()), int((w5 > 0).sum())), flush=True)
    keep = np.flatnonzero(w_old > 0)[:10000000]
    cj = lambda a_, b_: np.concatenate([M[a_][keep], M[b_][keep]])
    j = {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8), "pt": cj("pt1", "pt2").astype(np.float32),
         "gpt": cj("pt1", "pt2").astype(np.float64), "eta": cj("eta1", "eta2").astype(np.float32),
         "phi": cj("phi1", "phi2").astype(np.float32)}
    del M
    out = {"stride": stride, "cells": {}}
    for tag, w in (("old", w_old), ("v5", w5)):
        sums, meta = KB.model_cell_sums("J", None, j, w[keep], stride=stride)
        mom = KB.moments(sums, "J")
        out[tag] = {str(float(c)): {k: float(v) for k, v in mom[c].items()} for c in mom}
        print(tag, " ".join("%.4f" % mom[c]["fw"] for c in sorted(mom)), flush=True)
    json.dump(out, open(os.path.join(HERE, "kv5_shift.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kv5_shift.json")


if __name__ == "__main__":
    main()