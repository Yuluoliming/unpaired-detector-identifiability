# -*- coding: utf-8 -*-
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_background_layer"))
import bg_layer as BL
mod = json.load(open(os.path.join(HERE, "kbackend_theta0.json")))
z = np.load(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz"))
rows = {}
for res, key in (("Z", "os_Z"), ("J", "os_J")):
    s = BL.SETUP[res]
    c, win, lo, hi, x = BL.masks(res)
    MR = BL.MRES[res]
    h_all = z[key]
    cells = s["cells"] if res == "Z" else s["cells"]
    print(res, "cells", cells)
    print("  cell |      data n    data mean   data var |   model n   model mean  model var | dmean  dvar/var")
    for j, cell in enumerate(cells):
        h = h_all[j]
        n = h[0][win].sum(); s1 = h[1][win].sum(); s2 = h[2][win].sum()
        dmean_ = MR + s1 / n
        bw = float(s["edges"][1] - s["edges"][0])
        dvar_ = s2 / n - (s1 / n) ** 2 - bw * bw / 12.0
        m = mod["cells"][res]["moments"][str(cell)]
        if m["fw"] is None or not m["n"]:
            print("  %4d | %10.0f %11.4f %10.4f | (model has no entries)" % (cell, n, dmean_, dvar_))
            continue
        print("  %4d | %10.0f %11.4f %10.4f | %10.0f %11.4f %10.4f | %+6.3f  %+6.2f%%"
              % (cell, n, dmean_, dvar_, m["n"], m["mean"], m["var"], m["mean"] - dmean_,
                 100.0 * (m["var"] / dvar_ - 1.0)))
        rows["%s_%d" % (res, cell)] = {"data": [float(n), float(dmean_), float(dvar_)],
                                        "model": [float(m["n"]), float(m["mean"]), float(m["var"])]}
json.dump(rows, open(os.path.join(HERE, "kbackend_vs_data.json"), "w"), indent=1)
