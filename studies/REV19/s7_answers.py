"""REV19 step F: assemble answers.npz exactly as section 8 asks (eleven arrays)."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import OUT, NB_LO, NB_HI, NB_Y, NB_YT, NB_DP, NB_EH

t0 = time.time()
f = np.load(os.path.join(OUT, "fit.npz"))
w4 = np.load(os.path.join(OUT, "w0.npz"))
t = np.load(os.path.join(OUT, "tables.npz"))
ww = np.load(os.path.join(OUT, "weights.npz"))

answers = {
    "par": np.asarray(f["par"], dtype=np.float64).reshape(NB_Y, 3),
    "e1": np.asarray(f["e1"], dtype=np.float64).reshape(NB_LO),
    "e2": np.asarray(f["e2"], dtype=np.float64).reshape(NB_HI),
    "fit_passes": np.array(float(f["passes"]), dtype=np.float64),
    "yc": np.asarray(w4["yc"], dtype=np.float64).reshape(NB_Y),
    "T1": np.asarray(t["T1"], dtype=np.float64).reshape(NB_LO, NB_HI, NB_YT),
    "T2": np.asarray(t["T2"], dtype=np.float64).reshape(NB_DP, NB_EH),
    "rake_rounds": np.array(float(t["rounds"]), dtype=np.float64),
    "w0_sum": np.array(float(w4["w0"].sum()), dtype=np.float64),
    "w_first": np.asarray(ww["w_first"], dtype=np.float64).reshape(200000),
    "w_sum": np.array(float(ww["w_sum"]), dtype=np.float64),
}
np.savez(os.path.join(OUT, "answers.npz"), **answers)

chk = np.load(os.path.join(OUT, "answers.npz"))
print("keys: %s" % chk.files)
expect = {"par": (7, 3), "e1": (21,), "e2": (20,), "fit_passes": (), "yc": (7,),
          "T1": (21, 20, 9), "T2": (13, 8), "rake_rounds": (), "w0_sum": (),
          "w_first": (200000,), "w_sum": ()}
bad = 0
for k in expect:
    a = chk[k]
    good = (a.shape == expect[k]) and (a.dtype == np.float64) and bool(np.all(np.isfinite(a)))
    bad += 0 if good else 1
    print("  %-11s shape %-14s dtype %-8s finite %-5s %s"
          % (k, str(a.shape), a.dtype, bool(np.all(np.isfinite(a))), "OK" if good else "BAD"))
print("fit_passes = %d ; rake_rounds = %d" % (int(chk["fit_passes"]), int(chk["rake_rounds"])))
print("w0_sum = %.10e ; w_sum = %.10e ; sum(w_first) = %.10e"
      % (float(chk["w0_sum"]), float(chk["w_sum"]), float(chk["w_first"].sum())))
print("all eleven arrays present and finite: %s" % ("YES" if bad == 0 else "NO"))
print("answers.npz written ; %.1f s" % (time.time() - t0))
