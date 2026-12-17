"""REV19 step C: the nodes of 6.2 and w0 of 6.3, plus the T1/T2 bin index of every row."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import (KIT, OUT, E_LO, E_HI, E_PT, E_Y, E_YT, E_DP, E_EH,
                          NB_LO, NB_HI, NB_PT, NB_Y, NB_YT, NB_DP, NB_EH,
                          NpzReader, bin_clip, bin_idx)

t0 = time.time()
f = np.load(os.path.join(OUT, "fit.npz"))
par = f["par"]
r = NpzReader(KIT + r"\model_rows.npz")
N = r.n("mass")
CHUNK = 4_000_000
XL = np.log(22.0 / 30.0)


def curves(x):
    """L of all 7 |y| bins for every row: returns (7, n)"""
    xm = np.maximum(x, XL)
    d = np.minimum(x - XL, 0.0)
    q1 = xm + d
    q2 = 0.5 * xm * xm + XL * d
    return par[:, 0][:, None] - par[:, 1][:, None] * q1[None, :] \
        - par[:, 2][:, None] * q2[None, :]


# ------------------------------------------------------------------ pass 1: the nodes
sw = np.zeros(NB_Y)
swy = np.zeros(NB_Y)
n_above = 0
n_above_in = 0
for s in range(0, N, CHUNK):
    e = min(s + CHUNK, N)
    mass = r.read64("mass", s, e)
    pt_pre = r.read64("pt_pre", s, e)
    absy_pre = r.read64("absy_pre", s, e)
    mu_lo = r.read64("mu_lo", s, e)
    mu_hi = r.read64("mu_hi", s, e)
    abv = (mu_lo >= 8.0) & (mu_hi >= 13.0)
    n_above += int(abv.sum())
    sel = abv & (mass >= 2.95) & (mass < 3.25)
    n_above_in += int(sel.sum())
    if not sel.any():
        continue
    x = np.log(pt_pre[sel] / 30.0)
    b = np.exp(4.0 * x)
    iy = bin_clip(absy_pre[sel], E_Y, NB_Y)
    L = curves(x)                       # (7, n)
    for j in range(NB_Y):
        m = iy == j
        if m.any():
            ws = b[m] * np.exp(L[j, m])
            sw[j] += ws.sum()
            swy[j] += (ws * absy_pre[sel][m]).sum()
    print("  nodes pass: rows %d-%d  %.1f s" % (s, e, time.time() - t0))
yc = swy / sw
print("rows above the steps (all): %d ; of them in the window: %d" % (n_above, n_above_in))
print("nodes yc =", np.array2string(yc, precision=8))
print("rows per |y| bin of the nodes (weight sums) =", np.array2string(sw, precision=3))
assert np.all(np.diff(yc) > 0), "nodes are not increasing"

# ------------------------------------------------------- pass 2: w0 and the bin indexes
w0 = np.zeros(N)
t1 = np.zeros(N, dtype=np.int16)
t2 = np.zeros(N, dtype=np.int16)
fitm = np.zeros(N, dtype=bool)
for s in range(0, N, CHUNK):
    e = min(s + CHUNK, N)
    mass = r.read64("mass", s, e)
    pt_pre = r.read64("pt_pre", s, e)
    absy_pre = r.read64("absy_pre", s, e)
    mu_lo = r.read64("mu_lo", s, e)
    mu_hi = r.read64("mu_hi", s, e)
    absy = r.read64("absy", s, e)
    dphi = r.read64("dphi", s, e)
    abseta = r.read64("abs_eta_hi", s, e)
    inwin = (mass >= 2.95) & (mass < 3.25)
    abv = (mu_lo >= 8.0) & (mu_hi >= 13.0)
    w0c = np.zeros(e - s)
    fmc = np.zeros(e - s, dtype=bool)
    if abv.any():                   # w0 is defined for every row above the steps
        x = np.log(pt_pre[abv] / 30.0)
        b = np.exp(4.0 * x)
        ap = absy_pre[abv]
        j0 = np.searchsorted(yc, ap, side="right") - 1
        j0 = np.clip(j0, 0, 5)
        den = yc[j0 + 1] - yc[j0]
        fr = np.clip((ap - yc[j0]) / den, 0.0, 2.0)
        L = curves(x)
        Lj0 = L[j0, np.arange(j0.size)]
        Lj1 = L[j0 + 1, np.arange(j0.size)]
        w0c[abv] = b * np.exp(Lj0 * (1.0 - fr) + Lj1 * fr)
        fmc[abv] = inwin[abv]
    w0[s:e] = w0c
    fitm[s:e] = fmc
    # T1 / T2 bins of every row
    i1 = bin_clip(mu_lo, E_LO, NB_LO)
    i2 = bin_clip(mu_hi, E_HI, NB_HI)
    i3 = bin_clip(absy, E_YT, NB_YT)
    t1[s:e] = ((i1 * NB_HI + i2) * NB_YT + i3).astype(np.int16)
    j1 = bin_clip(dphi, E_DP, NB_DP)
    j2 = bin_clip(abseta, E_EH, NB_EH)
    t2[s:e] = (j1 * NB_EH + j2).astype(np.int16)
    print("  w0 pass: rows %d-%d  w0 sum so far %.6e  %.1f s"
          % (s, e, w0[:e].sum(), time.time() - t0))

print("w0 sum = %.10e ; rows with w0 > 0: %d ; fit rows: %d"
      % (w0.sum(), int((w0 > 0).sum()), int(fitm.sum())))
print("non-finite in w0: %d" % int((~np.isfinite(w0)).sum()))
print("t1 range %d..%d ; t2 range %d..%d" % (t1.min(), t1.max(), t2.min(), t2.max()))
np.savez(os.path.join(OUT, "w0.npz"), w0=w0, t1=t1, t2=t2, fitm=fitm, yc=yc,
         n_above=n_above, n_above_in=n_above_in, node_weights=sw)
print("w0.npz written ; %.1f s" % (time.time() - t0))
