"""REV19 step D: the tables T1, T2 of section 7."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import OUT, NB_LO, NB_HI, NB_Y, NB_YT, NB_DP, NB_EH
from rev19_algo import rake

t0 = time.time()
w = np.load(os.path.join(OUT, "w0.npz"))
h = np.load(os.path.join(OUT, "data_hist.npz"))
w0 = w["w0"]
t1i = w["t1"].astype(np.int64)
t2i = w["t2"].astype(np.int64)
fitm = w["fitm"]
g1 = h["g1"]
g2 = h["g2"]
n_t1 = NB_LO * NB_HI * NB_YT
n_t2 = NB_DP * NB_EH
print("fit rows %d ; T1 bins %d (filled by the data %d) ; T2 bins %d (filled %d, g2>=100 %d)"
      % (int(fitm.sum()), n_t1, int((g1 > 0).sum()), n_t2, int((g2 > 0).sum()),
         int((g2 >= 100).sum())))
print("w0 sum over fit rows %.10e" % float(w0[fitm].sum()))

T1, T2, rounds, move, m1, m2 = rake(w0, t1i, t2i, fitm, n_t1, n_t2, g1, g2, verbose=True)
print("rounds %d  last move %.3e" % (rounds, move))
fl1, fl2 = g1 > 0, g2 > 0
p1 = T1 * m1
p2 = T2 * m2
r1 = np.abs(p1[fl1] / g1[fl1] - 1.0)
r2 = np.abs(p2[fl2] / g2[fl2] - 1.0)
print("weighted model vs data: T1 bins max|/g1-1| %.3e (median %.3e) ; "
      "T2 bins max|/g2-1| %.3e (median %.3e)"
      % (float(r1.max()), float(np.median(r1)), float(r2.max()), float(np.median(r2))))
print("T1 zeros %d of %d ; T2 zeros %d of %d"
      % (int((T1 == 0).sum()), n_t1, int((T2 == 0).sum()), n_t2))
print("T1 finite %s ; T2 finite %s"
      % (bool(np.all(np.isfinite(T1))), bool(np.all(np.isfinite(T2)))))
print("T1 min %.6g max %.6g ; T2 min %.6g max %.6g"
      % (float(T1.min()), float(T1.max()), float(T2.min()), float(T2.max())))
print("T2 ok bins (g2>=100 & m2>0): %d ; norm implied = sum(g2 ok)/sum(n2*g2 ok) checked in code"
      % int(((g2 >= 100) & (m2 > 0)).sum()))
np.savez(os.path.join(OUT, "tables.npz"),
         T1=T1.reshape(NB_LO, NB_HI, NB_YT), T2=T2.reshape(NB_DP, NB_EH),
         rounds=rounds, last_move=move, m1=m1, m2=m2, p1=p1, p2=p2)
print("tables.npz written ; %.1f s" % (time.time() - t0))
