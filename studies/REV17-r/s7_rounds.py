# -*- coding: utf-8 -*-
"""Step 7: adjust the tables T and U, 20 rounds, then the closure (README 6.5, 6.6)."""
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

t0 = time.time()
A = np.asarray(np.load(os.path.join(OUT, "A.npy"), mmap_mode="r"), dtype=np.float64)
gx = np.asarray(np.load(os.path.join(OUT, "gx.npy"), mmap_mode="r"), dtype=np.float64)
gy = np.asarray(np.load(os.path.join(OUT, "gy.npy"), mmap_mode="r"), dtype=np.float64)
gu = np.load(os.path.join(OUT, "gu.npy")).astype(np.int64)
xc = np.load(os.path.join(OUT, "xc.npy"))
yc = np.load(os.path.join(OUT, "yc.npy"))
tgt_t = np.load(os.path.join(OUT, "target_T.npy"))
tgt_u = np.load(os.path.join(OUT, "target_U.npy"))
var_t = np.load(os.path.join(OUT, "var_T.npy"))
var_u = np.load(os.path.join(OUT, "var_U.npy"))
idx = np.load(os.path.join(OUT, "draw_idx.npy"))
tbin = np.load(os.path.join(OUT, "draw_tbin.npy")).astype(np.int64)
ubin = np.load(os.path.join(OUT, "draw_ubin.npy")).astype(np.int64)
nrows = A.size
print("rows %d ; pair-draws %d (%.1f s)" % (nrows, idx.size, time.time() - t0))

j0 = np.clip(np.searchsorted(yc, gy, side="right") - 1, 0, 4)
f = np.clip((gy - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0.0, 1.0)
rows_by_j = [np.nonzero(j0 == j)[0] for j in range(5)]
print("rows per j0:", [int(r.size) for r in rows_by_j])


def t_of_rows(t):
    out = np.empty(nrows, dtype=np.float64)
    for j in range(5):
        r = rows_by_j[j]
        if r.size == 0:
            continue
        ia = np.interp(gx[r], xc[:, j], t[:, j])
        ib = np.interp(gx[r], xc[:, j + 1], t[:, j + 1])
        out[r] = ia * (1.0 - f[r]) + ib * f[r]
    return out


t = np.ones((17, 6), dtype=np.float64)
U = np.ones((15, 10), dtype=np.float64)
ufree = np.zeros((15, 10), dtype=bool)
ufree[C.U_FREE, :] = True
rounds = []
for rnd in range(1, 21):
    w = A * t_of_rows(t) * U.reshape(-1)[gu]
    hm = np.bincount(tbin, weights=w[idx], minlength=102).reshape(17, 6)
    sel = (tgt_t > 50.0) & (hm > 0.0)
    oldt = t.copy()
    t[sel] = t[sel] * tgt_t[sel] / hm[sel]
    dmax_t = float(np.max(np.abs(t[sel] / oldt[sel] - 1.0))) if sel.any() else 0.0

    w = A * t_of_rows(t) * U.reshape(-1)[gu]
    hu = np.bincount(ubin, weights=w[idx], minlength=150).reshape(15, 10)
    upd = ufree & (hu > 0.0)
    oldU = U.copy()
    U[upd] = U[upd] * np.maximum(tgt_u[upd], 0.0) / hu[upd]
    nz = upd & (oldU > 0.0)
    dmax_u = float(np.max(np.abs(U[nz] / oldU[nz] - 1.0))) if nz.any() else 0.0
    n_to_zero = int(np.count_nonzero(upd & (U == 0.0)))
    rounds.append((rnd, dmax_t, dmax_u, int(sel.sum()), int(upd.sum()), n_to_zero))
    print("  round %2d: max rel change T %.6f (%d bins), U %.6f (%d bins, %d to 0) (%.1f s)"
          % (rnd, dmax_t, int(sel.sum()), dmax_u, int(upd.sum()), n_to_zero,
             time.time() - t0), flush=True)

w = A * t_of_rows(t) * U.reshape(-1)[gu]
hm = np.bincount(tbin, weights=w[idx], minlength=102).reshape(17, 6)
hu = np.bincount(ubin, weights=w[idx], minlength=150).reshape(15, 10)


def closure(x, y, v):
    s = x.sum() / y.sum()
    sel = x > 50.0
    if not sel.any():
        return float("nan"), 0
    return float(np.sum((x[sel] - s * y[sel]) ** 2 / np.maximum(v[sel], 1.0))), int(sel.sum())


cl = np.array([
    closure(tgt_t.sum(axis=1), hm.sum(axis=1), var_t.sum(axis=1))[0],
    closure(tgt_t.sum(axis=0), hm.sum(axis=0), var_t.sum(axis=0))[0],
    closure(tgt_u.sum(axis=1), hu.sum(axis=1), var_u.sum(axis=1))[0],
    closure(tgt_u.sum(axis=0), hu.sum(axis=0), var_u.sum(axis=0))[0],
], dtype=np.float64)
ncl = [
    closure(tgt_t.sum(axis=1), hm.sum(axis=1), var_t.sum(axis=1))[1],
    closure(tgt_t.sum(axis=0), hm.sum(axis=0), var_t.sum(axis=0))[1],
    closure(tgt_u.sum(axis=1), hu.sum(axis=1), var_u.sum(axis=1))[1],
    closure(tgt_u.sum(axis=0), hu.sum(axis=0), var_u.sum(axis=0))[1],
]

print("closure (pair pT, |y|, softer muon, harder muon):")
for name, c, n in zip(["pair pT", "|y|", "softer muon", "harder muon"], cl, ncl):
    print("  %-12s chi2 = %.4f over %d bins (target > 50)" % (name, c, n))
print("sum of weights over rows: %.6f ; first 200000 shown separately" % float(w.sum()))
print("all finite: ", bool(np.all(np.isfinite(t)) and np.all(np.isfinite(U))
                           and np.all(np.isfinite(w)) and np.all(np.isfinite(cl))))

np.save(os.path.join(OUT, "T.npy"), t)
np.save(os.path.join(OUT, "U_table.npy"), U)
np.save(os.path.join(OUT, "closure.npy"), cl)
np.save(os.path.join(OUT, "model_hm.npy"), hm)
np.save(os.path.join(OUT, "model_hu.npy"), hu)
np.save(os.path.join(OUT, "w_first.npy"), w[:200000].copy())
np.save(os.path.join(OUT, "w_sum.npy"), np.array([float(w.sum())]))
with open(os.path.join(OUT, "rounds_log.txt"), "w", encoding="utf-8") as fh:
    fh.write("round  max_rel_change_T  n_bins_T  max_rel_change_U  n_bins_U  n_U_to_zero\n")
    for r, dt, du, nt, nu, nz in rounds:
        fh.write("%5d  %.8e  %5d  %.8e  %5d  %5d\n" % (r, dt, nt, du, nu, nz))
print("elapsed %.1f s" % (time.time() - t0))
