import sys, time, glob
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *
t0 = time.time()
ybins, ptedges, M = load_meas()
own = np.load(OUT + r"\own_step.npz")["own"].reshape(46, 8)
meas = M.reshape(46, 8)
files = sorted(glob.glob(GEN + r"\part_*.bin"))[:24]
print(len(files), files[0][-18:], files[-1][-18:])
As, gxs, gys, gus = [], [], [], []
nan_rows = 0
for f in files:
    d = np.fromfile(f, dtype=np.float32).reshape(-1, 22).astype(np.float64)
    c, phi = angles(d[:, 16], d[:, 17], d[:, 18], d[:, 19], d[:, 20], d[:, 21])
    nan_rows += int((~np.isfinite(c) | ~np.isfinite(phi)).sum())
    bi = angular_bin(d[:, 14], d[:, 15], ybins, ptedges)
    A = arow(c, phi, bi, own, meas)
    As.append(A); gxs.append(np.log1p(d[:, 1])); gys.append(np.abs(d[:, 2]))
    lo = np.minimum(d[:, 3], d[:, 7]); hi = np.maximum(d[:, 3], d[:, 7])
    gus.append(cbin(lo, U_SOFT) * NH + cbin(hi, U_HARD))
    print(f[-18:], len(d), "%.1fs" % (time.time() - t0), flush=True)
A = np.concatenate(As); gx = np.concatenate(gxs); gy = np.concatenate(gys); gu = np.concatenate(gus)
np.savez(OUT + r"\rows_step.npz", A=A, gx=gx, gy=gy, gu=gu)
print("rows", len(A), "nonfinite angle rows", nan_rows)
print("A min %.6g max %.6g sum %.10g" % (A.min(), A.max(), A.sum()))
print("A == 0.2:", int((A == 0.2).sum()), " A == 5:", int((A == 5.0).sum()), " A==1 exactly:", int((A == 1.0).sum()))
print("nonfinite A", int((~np.isfinite(A)).sum()), "nonfinite gx,gy", int((~np.isfinite(gx)).sum()), int((~np.isfinite(gy)).sum()))
print("time %.1f" % (time.time() - t0))
