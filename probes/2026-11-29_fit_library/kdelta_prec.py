# -*- coding: utf-8 -*-
"""How well the data pin each cell's normalisation: sigma(N_m)/N_m at the design solution."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
import kfit as KF
import kjoint as KJ
import kdelta as KD

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
KD.KF = KF
KD.KJ = KJ
KJ.KF = KF

D = json.load(open(os.path.join(HERE, "kdelta.json"), encoding="utf-8"))
x = np.array(D["variants"]["design"]["par"], float)
x0 = np.array(json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))["par"], float)
ctx = {r: KJ.setup(r) for r in ("Z", "J")}
for res in ("Z", "J"):
    b = ctx[res]
    b["C4"] = KF.whiteners(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
    b["nrow"] = KF.residuals(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                             b["N_m0"], b["C4"], 0.2).size
J = KD.jac_of(x, ctx, D["variants"]["design"]["sigma_delta"])
cov = KF.scaled_cov(J.T @ J)
sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
out = {}
for res, off in (("Z", 12), ("J", 32)):
    cells = KF.CELLS[res]
    rows = {}
    for k, c in enumerate(cells):
        i = off + 4 * k
        rows[str(c)] = {"N_m": float(x[i]), "sigma_Nm": float(sig[i]),
                        "rel": float(sig[i] / x[i])}
    out[res] = rows
    rels = [rows[str(c)]["rel"] for c in cells]
    print("%s sigma(N_m)/N_m  min %.4f  max %.4f  median %.4f" % (res, min(rels), max(rels),
                                                                 float(np.median(rels))), flush=True)
json.dump(out, open(os.path.join(HERE, "kdelta_prec.json"), "w", encoding="utf-8"), indent=1)
print("wrote kdelta_prec.json", flush=True)
