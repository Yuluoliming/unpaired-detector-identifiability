"""Step 5: the tables T1, T2 (section 7) and the final weight w of every row."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()
w0 = np.load(OUT + r"\row_w0.npy")
t1 = np.load(OUT + r"\row_t1.npy")
t2 = np.load(OUT + r"\row_t2.npy")
inwin = np.load(OUT + r"\row_inwin.npy")
above = np.load(OUT + r"\row_above.npy")
ds = np.load(OUT + r"\data_side.npz")
g1 = ds["g1"]; g2 = ds["g2"]
print("fit rows (w0>0 and in window):", int(np.sum((w0 > 0) & inwin)))
print("rows with w0>0:", int(np.sum(w0 > 0)))

# only the fit rows carry weight in the rake; zeros elsewhere do not contribute
w0fit = np.where(inwin, w0, 0.0)
rk = I.rake(w0fit, t1.astype(np.int64), t2.astype(np.int64), g1, g2)
T1 = rk["T1"]; T2 = rk["T2"]
print("rake rounds %d, last move %.6e" % (rk["rounds"], rk["move"]))
print("T1 zero bins %d of %d ; T2 zero bins %d of %d"
      % (int(np.sum(T1 == 0)), T1.size, int(np.sum(T2 == 0)), T2.size))

T1f = T1.ravel(); T2f = T2.ravel()
print("final closure: sum over fit rows of w0*T1*T2 per T1 bin vs g1/g1:")
pred = w0fit * T1f[t1] * T2f[t2]
m1 = np.bincount(t1, weights=pred, minlength=T1f.size)
m2 = np.bincount(t2, weights=pred, minlength=T2f.size)
s1 = g1 > 0
print("  max |m1/g1 - 1| on g1>0 bins = %.3e" % float(np.max(np.abs(m1[s1] / g1[s1] - 1))))
ok = g2 >= 100
print("  max |m2/g2 - 1| on g2>=100 bins = %.3e" % float(np.max(np.abs(m2[ok] / g2[ok] - 1))))

w = w0 * T1f[t1] * T2f[t2]
print("w sum", repr(float(w.sum())))
print("w finite:", bool(np.all(np.isfinite(w))))
print("rows with w != 0:", int(np.sum(w != 0)), " of which out of window:",
      int(np.sum((w != 0) & ~inwin)))
np.save(OUT + r"\row_w.npy", w)
np.savez(OUT + r"\tables.npz", T1=T1, T2=T2, rake_rounds=np.array(float(rk["rounds"])),
         move=np.array(rk["move"]), w_sum=np.array(float(w.sum())),
         w_first=w[:200000], w0fit_sum=np.array(float(w0fit.sum())))
print("elapsed %.1f s" % (time.time() - t0))
