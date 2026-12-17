# -*- coding: utf-8 -*-
"""Dump the JPG2 pool with the fifth-version weights, every second kept row, for the derivative pass.

Why: the fit's derivative table was compiled on the cached npz (ktheta_v5_J.json) and krefit_jpg2.py reused it when
the pool was swapped, which is a shortcut written into that script's docstring.  This file writes the pool the fit
now uses, so ktheta_jpg2.py can repeat the derivative pass on it.  Every second kept row is kept: the file stays at
about 1.1 GB and the kernel sees about 27M rows, while the derivatives are ratios and the row subset only adds noise.

Selection and weights are exactly kpool_v5.one_file's: the wide generator-level mass range 2.60-3.55, the cached
npz's muon pT cut 7.5/12.5, the twelve ONIA cells, and kv5.weights_v5.

Predictions, written before the run:
  A1  the subset's stride-1 window moments equal kpool_v5.json's jpg2_all to 0.03 MeV on the mean and 0.3 percent on
      the variance (the half-sample noise is 0.034 MeV and 0.36 percent, measured on the file halves);
  A2  the kept-row count is between 26.0M and 27.2M, half of the 53,439,420 above-step rows.

usage: python -B kpool_dump.py   (GPU, one kernel evaluation).  Writes the npz next to kv5.CACHE and kpool_dump.json.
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
import kfit as KF  # noqa: E402
import kpool_v5 as KP  # noqa: E402
import kv5 as KV  # noqa: E402

REC5 = os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz")
OUT = os.path.join(os.path.dirname(KV.CACHE), "jpg2_pool_250_half.npz")
KEYS = ("q", "pt", "gpt", "eta", "phi")


def files():
    return sorted(glob.glob("D:/otus_program_data/JPG2/hi_*.bin")) + \
        sorted(glob.glob("D:/otus_program_data/JPG2/lo_*.bin"))


def main():
    rec5 = np.load(REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    fs = files()
    print("files %d" % len(fs), flush=True)
    p1 = {k: [] for k in KEYS}    # first muon blocks, file by file
    p2 = {k: [] for k in KEYS}    # second muon blocks
    ws = []
    n_keep = 0
    t0 = time.time()
    for i, f in enumerate(fs):
        pool, n_all, w = KP.one_file(f, rec5)
        if pool is None:
            continue
        take = np.arange(0, pool["n"], 2)
        n1 = pool["n"]
        for k in KEYS:
            a = pool[k]                      # per file: [first muon block | second muon block]
            p1[k].append(a[take])
            p2[k].append(a[n1 + take])
        ws.append(w[take])
        n_keep += take.size
        if (i + 1) % 25 == 0:
            print("%3d files, %8.3fM kept rows, %.0f s" % (i + 1, n_keep / 1e6, time.time() - t0), flush=True)
    j = {"n": int(n_keep)}
    for k in KEYS:
        j[k] = np.concatenate(p1[k] + p2[k])   # all first muons, then all second muons: the kernel's layout
    w = np.concatenate(ws)
    print("pool %d rows, %d files, sum w %.1f" % (j["n"], len(fs), float(w.sum())), flush=True)

    np.savez(OUT, n=np.array([j["n"]]), w=w.astype(np.float64), **{k: j[k] for k in KEYS})
    print("wrote %s (%.2f GB)" % (OUT, os.path.getsize(OUT) / 1e9), flush=True)

    sums, meta = KB.model_cell_sums("J", None, j, None, None, 1, 1, w_override=w)
    moms = KB.moments(sums, "J")
    out = {"n": int(j["n"]), "files": len(fs), "sum_w": float(w.sum()),
           "moments": {str(c): {k: float(v) for k, v in d.items()} for c, d in moms.items()},
           "meta": meta}
    ref = json.load(open(os.path.join(HERE, "kpool_v5.json"), encoding="utf-8"))
    cmp_ = {}
    for c, d in moms.items():
        r = ref["cells"].get(str(c), {}).get("jpg2_all")
        if r is None:
            continue
        cmp_[str(c)] = {"dmean_MeV": 1e3 * (d["mean"] - r["mean"]),
                        "dvar_percent": 100.0 * (d["var"] / r["var"] - 1.0)}
    out["vs_kpool_v5"] = cmp_
    print("vs kpool_v5 jpg2_all: max |dmean| %.3f MeV, max |dvar| %.2f percent"
          % (max(abs(v["dmean_MeV"]) for v in cmp_.values()),
             max(abs(v["dvar_percent"]) for v in cmp_.values())), flush=True)
    json.dump(out, open(os.path.join(HERE, "kpool_dump.json"), "w", encoding="utf-8"), indent=1)

if __name__ == "__main__":
    main()
