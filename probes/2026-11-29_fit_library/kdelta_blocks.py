# -*- coding: utf-8 -*-
"""Where the sigma_delta change spends its chi2: the same frozen whitening, residuals split into row blocks.
Reads kdelta.json; writes kdelta_blocks.json."""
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
x0 = np.array(json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))["par"], float)
ctx = {r: KJ.setup(r) for r in ("Z", "J")}
for res in ("Z", "J"):
    b = ctx[res]
    b["C4"] = KF.whiteners(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
    b["nrow"] = KF.residuals(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                             b["N_m0"], b["C4"], 0.2).size

out = {"variants": {}}
for name, v in D["variants"].items():
    x = np.array(v["par"], float)
    r = KD.r_of(x, ctx, v["sigma_delta"])
    off = 0
    blocks = {}
    for res in ("Z", "J"):
        nrow = int(ctx[res]["nrow"])
        ncell = len(KF.CELLS[res])
        nb = (nrow - 12 - ncell) // ncell - 5
        rr = r[off:off + nrow]
        off += nrow
        i = 0
        ctrl = 0.0
        win4 = 0.0
        tail = 0.0
        for k in range(ncell):
            ctrl += float(rr[i:i + nb] @ rr[i:i + nb])
            i += nb
            win4 += float(rr[i:i + 4] @ rr[i:i + 4])
            i += 4
            tail += float(rr[i] ** 2)
            i += 1
        th = float(rr[i:i + 12] @ rr[i:i + 12])
        i += 12
        dl = float(rr[i:i + ncell] @ rr[i:i + ncell])
        blocks[res] = {"nb": int(nb), "ctrl": ctrl, "window4": win4, "tail": tail, "theta_prior": th,
                       "delta_prior": dl, "total": ctrl + win4 + tail + th + dl}
    tot = float(r @ r)
    out["variants"][name] = {"sigma_delta": v["sigma_delta"], "chi2": tot, "blocks": blocks}
    print("%-7s chi2 %8.2f | Z ctrl %7.2f win %7.2f tail %6.2f th %5.2f dl %5.2f | J ctrl %7.2f win %7.2f "
          "tail %6.2f th %5.2f dl %5.2f" % (name, tot, blocks["Z"]["ctrl"], blocks["Z"]["window4"],
                                            blocks["Z"]["tail"], blocks["Z"]["theta_prior"],
                                            blocks["Z"]["delta_prior"], blocks["J"]["ctrl"],
                                            blocks["J"]["window4"], blocks["J"]["tail"],
                                            blocks["J"]["theta_prior"], blocks["J"]["delta_prior"]), flush=True)
json.dump(out, open(os.path.join(HERE, "kdelta_blocks.json"), "w", encoding="utf-8"), indent=1)
print("wrote kdelta_blocks.json", flush=True)
