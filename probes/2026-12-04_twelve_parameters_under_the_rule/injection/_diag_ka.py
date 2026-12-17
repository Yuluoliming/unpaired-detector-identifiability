# -*- coding: utf-8 -*-
"""Diagnostic of the known answer KA (noise-free pseudo-experiment gives 7.6e-3 sigma, not < 1e-3)."""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kruninj5 as K  # noqa: E402

F, KB, KF, RES = K.F, K.KB, K.KF, K.RES
x_t = np.array(K.KB4["par"], float)
ctx = F.new_context()
F.freeze(ctx, x_t)
K.use_calibration(True)
real = {res: ctx[res]["data"] for res in RES}
data, _, _, _ = K.draw(ctx, x_t, np.random.default_rng(1), noise=False)
for res in RES:
    ctx[res]["data"] = data[res]
    ctx[res]["N_m0"] = {c: float(KB.block_par(x_t, res)[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}
ctx["sd"] = None
K.freeze_toy(ctx, x_t)
r = K.r_of_cal(x_t, ctx)
print("rows", r.size, "max |r| at truth, noise-free:", np.abs(r).max())
idx = np.argsort(-np.abs(r))[:12]
for i in idx:
    print(i, r[i])
print("sum r^2 =", float(r @ r))
# which block holds the large rows: control, window(4), yield (per cell) layout as r_of_cal builds it
pos = 0
for res in RES:
    for k, c in enumerate(KF.CELLS[res]):
        nb = len(ctx[res]["recs"][k]["xc"])
        seg = r[pos:pos + nb + 4]
        print(res, "cell", c, "max|control|", float(np.abs(seg[:nb]).max()), "max|window|", float(np.abs(seg[nb:]).max()))
        pos += nb + 4
    ny = len(KF.CELLS[res])
    print(res, "yield rows", np.round(r[pos:pos + ny], 4).tolist())
    pos += ny
