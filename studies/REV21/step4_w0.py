"""Step 4: the nodes yc (section 6.2) and w0 of every row (section 6.3)."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()
fit = np.load(OUT + r"\fit.npz")
par = fit["par"]
pt_pre = np.load(OUT + r"\row_pt_pre.npy")
absy_pre = np.load(OUT + r"\row_absy_pre.npy")
above = np.load(OUT + r"\row_above.npy")
inwin = np.load(OUT + r"\row_inwin.npy")
N = pt_pre.size
print("rows", N)

chunk = 2_000_000
sw = np.zeros(I.N_Y); sa = np.zeros(I.N_Y)
for a in range(0, N, chunk):
    b = min(a + chunk, N)
    pp = pt_pre[a:b].astype(np.float64)
    ap = absy_pre[a:b].astype(np.float64)
    sel = inwin[a:b] & above[a:b]
    if not np.any(sel):
        continue
    x = np.log(pp / 30.0)
    iy = I.bin_of(ap, I.Y, I.N_Y)
    B = (pp / 30.0) ** 4
    sg = par[iy]
    ws = B * np.exp(I.curve_L(x, sg[:, 0], sg[:, 1], sg[:, 2]))
    ws = np.where(sel, ws, 0.0)
    s = np.bincount(iy, weights=ws, minlength=I.N_Y)
    sa += np.bincount(iy, weights=ap * ws, minlength=I.N_Y)
    sw += s
print("sum of w_step per |y| bin:", np.array2string(sw, precision=6))
yc = sa / sw
print("yc:", np.array2string(yc, precision=8))
print("differences yc[j+1]-yc[j]:", np.array2string(np.diff(yc), precision=8))

w0 = np.zeros(N)
w0sum = 0.0
for a in range(0, N, chunk):
    b = min(a + chunk, N)
    pp = pt_pre[a:b].astype(np.float64)
    ap = absy_pre[a:b].astype(np.float64)
    x = np.log(pp / 30.0)
    B = (pp / 30.0) ** 4
    j0 = np.searchsorted(yc, ap, side="right") - 1
    j0 = np.clip(j0, 0, I.N_Y - 2)
    f = np.clip((ap - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0.0, 2.0)
    sg0 = par[j0]
    sg1 = par[j0 + 1]
    L0 = I.curve_L(x, sg0[:, 0], sg0[:, 1], sg0[:, 2])
    L1 = I.curve_L(x, sg1[:, 0], sg1[:, 1], sg1[:, 2])
    w = B * np.exp(L0 * (1.0 - f) + L1 * f)
    w = np.where(above[a:b], w, 0.0)
    w0[a:b] = w
    w0sum += float(np.sum(w))
print("w0 sum", repr(w0sum))
print("w0 > 0 rows", int(np.sum(w0 > 0)), " finite:", bool(np.all(np.isfinite(w0))))
print("w0 min/max over above-step rows", float(w0[above].min()), float(w0[above].max()))
np.save(OUT + r"\row_w0.npy", w0)
np.savez(OUT + r"\nodes.npz", yc=yc, w0_sum=np.array(w0sum))
print("elapsed %.1f s" % (time.time() - t0))
