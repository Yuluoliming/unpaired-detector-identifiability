"""Does the v5 J/psi weight recipe move the model's window moments enough to matter?

The fit library's J/psi model pool was built from the cached model_hi_100 npz with the OLD step4
recipe weights (jpsi_weight_recipe.npz); the note after the data fit recorded the v5 pool as the
next thing to rebuild, because the J/psi fit does not close (chi2/ndf 1.881) and the suspicion is
that the old weights move the reconstructed mass around per cell.

This script measures the lever without refitting: same pool rows, same kernel, same stride as
ktheta_full.json, only the per-row weight changes from step4 to v5.  Prints, per J/psi cell, the
change in the window mean (MeV) and the ratio of window variances, then the size of the change in
units of the mean row's data error if that error is available.
"""
import os, sys, json
import numpy as np
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
for p in ("probes/2026-11-29_background_layer", "task_book/G3_payload", "probes/2026-11-29_fit_library"):
    sys.path.insert(0, os.path.join(ROOT, p))
import kbackend as KB
import kv5 as KV
import kpool_compare as KC

HERE = os.path.join(ROOT, "probes", "2026-11-29_fit_library")
kt = json.load(open(os.path.join(HERE, "ktheta_full.json"), encoding="utf-8"))
stride = int(kt.get("stride", 8))
base_old = kt["res"]["J"]["base"]
print("stride from ktheta_full.json:", stride, flush=True)

CACHE = r"D:\otus_program_data\probe_cache\jpsi_weights_2026-11-28\model_hi_000_100.npz"
M = {k: v for k, v in np.load(CACHE).items()}
print("keys", sorted(M.keys()), flush=True)
print("rows", M["pt"].shape, flush=True)
keep = np.ones(M["pt"].shape[0], dtype=bool)
pool = KC.pool_of(M, keep)
print("pool n", pool["n"], flush=True)
rec = np.load(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz"))
r5 = {k: rec[k] for k in rec.files}
Mw = {"pt_pre": M["pt_pre"], "absy_pre": M["absy_pre"], "mu_lo": M["mu_lo"], "mu_hi": M["mu_hi"],
      "absy": np.abs(M["absy"]), "dphi": M["dphi"], "abs_eta_hi": M["abs_eta_hi"], "mass": M["mass"]}
w5 = KV.weights_v5(Mw, r5)
print("w5 sum %.1f  nonzero frac %.4f" % (float(w5.sum()), float((w5 > 0).mean())), flush=True)
sums, meta = KB.model_cell_sums("J", None, pool, w5, None, 1, stride)
mom = KB.moments(sums, "J")
out = {"stride": stride, "cache": CACHE, "w5_sum": float(w5.sum()), "cells": {}}
print("%5s %10s %10s %9s %8s %8s" % ("cell", "old mean", "v5 mean", "d mean", "var ratio", "n_eff"))
for c in sorted(mom, key=lambda x: int(x)):
    o = base_old[str(c)]
    m = mom[c]
    d = (m["mean"] - o["mean"]) * 1000.0
    out["cells"][str(c)] = {"mean_old": float(o["mean"]), "mean_v5": float(m["mean"]), "dmean_MeV": float(d),
                            "var_old": float(o["var"]), "var_v5": float(m["var"]),
                            "var_ratio": float(m["var"] / o["var"]), "n_eff": float(m["n"]), "fw": float(m["fw"])}
    print("%5d %10.4f %10.4f %9.2f %8.4f %8.0f" % (c, o["mean"], m["mean"], d, m["var"] / o["var"], m["n"]), flush=True)
json.dump(out, open(os.path.join(HERE, "kjv5_moments.json"), "w", encoding="utf-8"), indent=1)
dm = [abs(v["dmean_MeV"]) for v in out["cells"].values()]
print("max |d mean| %.2f MeV ; median %.2f MeV" % (max(dm), float(np.median(dm))))
