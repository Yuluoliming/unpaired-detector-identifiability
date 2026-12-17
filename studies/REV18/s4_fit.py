import sys, time
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *
t0 = time.time()
r = np.load(OUT + r"\rows_step.npz"); A, gx, gy, gu = r["A"], r["gx"], r["gy"], r["gu"]
d = np.load(OUT + r"\data_step.npz")
k = np.load(KIT + r"\kernel_pairs.npz")
idx = k["idx"]; ptd = k["pt"]; absyd = k["absy"]; lo = k["lo"]; hi = k["hi"]
print("pair-draws", len(idx), "idx min/max", idx.min(), idx.max(), "rows", len(A), flush=True)
assert idx.max() < len(A) and idx.min() >= 0
def log(s): print(s, "%.1fs" % (time.time() - t0), flush=True)
out = run_fit(A, gx, gy, gu, idx, ptd, absyd, lo, hi, d["target_T"], d["var_T"], d["target_U"], d["var_U"], 20, log)
np.savez(OUT + r"\fit_step.npz", **{kk: out[kk] for kk in ("xc", "yc", "T", "U", "closure", "changes", "j0", "f", "hm", "hu")}, nbins=np.array(out["nbins"]))
print("closure", out["closure"], "bins used", out["nbins"])
print("yc", out["yc"])
print("T min/max", out["T"].min(), out["T"].max(), "U min/max", out["U"].min(), out["U"].max())
print("time %.1f" % (time.time() - t0))
