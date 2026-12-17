"""REV19 step B: the spectrum fit of section 5.6."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import OUT, E_LO, E_HI, curve_q
from rev19_algo import fit_spectrum

t0 = time.time()
g = np.load(os.path.join(OUT, "groups.npz"))
h = np.load(os.path.join(OUT, "data_hist.npz"))
B = g["B"]
xg = g["xg"]
iy = g["iy"].astype(np.int64)
ilo = g["ilo"].astype(np.int64)
ihi = g["ihi"].astype(np.int64)
ipt = g["ipt"].astype(np.int64)
d_lo = h["d_lo"]
d_hi = h["d_hi"]
d_pt = h["d_pt"]
v_pt = h["v_pt"]
print("groups %d ; d_lo sum %.6f ; non-zero d_lo bins %s"
      % (B.size, float(d_lo.sum()), np.array2string(np.where(d_lo != 0)[0])))
free1 = (E_LO[1:] <= 14.0) & (d_lo > 0)
free2 = (E_HI[1:] <= 20.0) & (d_hi > 0)
print("free e1 bins: %d %s" % (int(free1.sum()), np.array2string(np.where(free1)[0])))
print("free e2 bins: %d %s" % (int(free2.sum()), np.array2string(np.where(free2)[0])))
print("valid (|y|,pT) bins: %d ; per |y| bin %s"
      % (int((d_pt > 300).sum()), [int((d_pt[j] > 300).sum()) for j in range(7)]))
print("groups with no PT bin: %d" % int((ipt >= 20).sum()))

q1, q2 = curve_q(xg)
par, e1, e2, passes, change, m_pt, valid = fit_spectrum(
    B, q1, q2, iy, ilo, ihi, ipt, d_lo, d_hi, d_pt, v_pt, verbose=True)
print("passes %d  last change %.3e" % (passes, change))
print("par (s0, n0, c):")
for j in range(7):
    print("  |y| bin %d  s0=%+.6f  n0=%+.6f  c=%+.6f" % (j, par[j, 0], par[j, 1], par[j, 2]))
print("e1 =", np.array2string(e1, precision=6))
print("e2 =", np.array2string(e2, precision=6))
ok = valid & (m_pt > 0)
print("valid bins with m_pt > 0: %d of %d" % (int(ok.sum()), int(valid.sum())))
rr = np.zeros((7, 20))
rr[ok] = np.log(d_pt[ok] / m_pt[ok])
print("pull-like r = ln(d_pt/m_pt) on valid bins: max |r| = %.4f ; rms = %.4f"
      % (float(np.max(np.abs(rr[ok]))), float(np.std(rr[ok]))))
np.savez(os.path.join(OUT, "fit.npz"), par=par, e1=e1, e2=e2, passes=passes,
         last_change=change, m_pt=m_pt, valid=valid)
print("fit.npz written ; %.1f s" % (time.time() - t0))
