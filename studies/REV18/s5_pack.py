import sys, time
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *
t0 = time.time()
r = np.load(OUT + r"\rows_step.npz"); A, gx, gy, gu = r["A"], r["gx"], r["gy"], r["gu"]
o = np.load(OUT + r"\own_step.npz"); d = np.load(OUT + r"\data_step.npz"); f = np.load(OUT + r"\fit_step.npz")
w = w_rows(A, gx, f["j0"], f["f"], gu, f["xc"], f["T"], f["U"])
ans = dict(own=o["own"].astype(float), A_first=A[:200000].astype(float), A_sum=np.array(A.sum(), float)[()],
           target_T=d["target_T"], target_U=d["target_U"], xc=f["xc"], yc=f["yc"], T=f["T"], U=f["U"], closure=f["closure"],
           w_first=w[:200000], w_sum=np.array(w.sum(), float)[()])
ans = {k: np.asarray(v, dtype=np.float64) for k, v in ans.items()}
np.savez(OUT + r"\answers.npz", **ans)
for k, v in ans.items():
    print(k, v.shape, "finite" if np.isfinite(v).all() else "NOT ALL FINITE (nan %d)" % int(np.isnan(v).sum()))
print("w_sum %.10g A_sum %.10g w min %.6g max %.6g" % (w.sum(), A.sum(), w.min(), w.max()))
print("rows with w == 0:", int((w == 0).sum()))
print("closure", ans["closure"])
print("xc nodes nonincreasing columns:", int((np.diff(ans["xc"], axis=0) <= 0).sum()))
