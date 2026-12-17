"""REV19 step E: the final weight w = w0*T1*T2 of every row (section 7, last line)."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import OUT, NB_LO, NB_HI, NB_YT, NB_DP, NB_EH

t0 = time.time()
w = np.load(os.path.join(OUT, "w0.npz"))
t = np.load(os.path.join(OUT, "tables.npz"))
w0 = w["w0"]
t1i = w["t1"].astype(np.int64)
t2i = w["t2"].astype(np.int64)
T1 = t["T1"].reshape(-1)
T2 = t["T2"].reshape(-1)

ww = w0 * T1[t1i] * T2[t2i]
print("rows %d ; w0 sum %.10e ; w sum %.10e" % (ww.size, float(w0.sum()), float(ww.sum())))
print("rows with w > 0: %d ; rows with w == 0: %d" % (int((ww > 0).sum()), int((ww == 0).sum())))
print("rows with w < 0: %d ; non-finite: %d"
      % (int((ww < 0).sum()), int((~np.isfinite(ww)).sum())))
print("w first 200000: sum %.10e ; min %.6e ; max %.6e"
      % (float(ww[:200000].sum()), float(ww[:200000].min()), float(ww[:200000].max())))
print("ratio w_sum / w0_sum = %.10f" % (float(ww.sum()) / float(w0.sum())))
np.savez(os.path.join(OUT, "weights.npz"), w_sum=float(ww.sum()),
         w_first=ww[:200000].astype(np.float64), w0_sum=float(w0.sum()),
         n_rows=ww.size, n_w_pos=int((ww > 0).sum()))
print("weights.npz written ; %.1f s" % (time.time() - t0))
