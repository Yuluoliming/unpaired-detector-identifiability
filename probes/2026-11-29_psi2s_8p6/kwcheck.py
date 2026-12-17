# -*- coding: utf-8 -*-
"""Known-answer check of the psi(2S) weight application: my w must equal the recipe's stored first weights."""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-29_fit_library"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import psi2s_weight as PS  # noqa: E402
import kv5 as KV  # noqa: E402

rec = np.load(os.path.join(ROOT, "probes", "2026-11-29_psi2s_bg_norm", "v2", "psi2s_weight_recipe.npz"))
print("recipe keys:", sorted(rec.files))
for k in sorted(rec.files):
    print("  %-28s %s" % (k, getattr(rec[k], "shape", "?")))
M = PS.load_model(1)
print("load_model(1): rows", M["mass"].size, "sum mass %.4f" % M["mass"].sum())
w = KV.weights_v5(M, rec)
print("my w: nonzero %d, sum %.3f, mean %.5f, max %.4f" % (int((w > 0).sum()), w.sum(), w[w > 0].mean(), w.max()))
for k in rec.files:
    if "w" in k.lower():
        a = np.asarray(rec[k])
        print("stored %s: size %d sum %s" % (k, a.size, ("%.4f" % a.sum()) if a.dtype.kind == "f" else "-"))
        if a.dtype.kind == "f" and a.ndim == 1 and a.size <= w.size:
            n = min(a.size, w.size)
            d = np.abs(a[:n] - w[:n]).max()
            print("  vs my first %d rows: max |diff| %.3e ; sums mine %.4f stored %.4f"
                  % (n, d, w[:n].sum(), a[:n].sum()))
