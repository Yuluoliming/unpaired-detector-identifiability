import sys, time, glob
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *
t0 = time.time()
ybins, ptedges, M = load_meas()
nb = 2 * 23
cnt = np.zeros(nb); sums = np.zeros((nb, 8)); nrows = 0; nan_rows = 0
files = sorted(glob.glob(GEN + r"\full_*.bin"))
print(len(files), "full files")
for f in files:
    d = np.fromfile(f, dtype=np.float32).reshape(-1, 22)
    nrows += len(d)
    d = d[(d[:, 11] >= 80) & (d[:, 11] < 100)].astype(np.float64)
    bi = angular_bin(d[:, 14], d[:, 15], ybins, ptedges)
    k = bi >= 0
    d = d[k]; bi = bi[k]
    c, phi = angles(d[:, 16], d[:, 17], d[:, 18], d[:, 19], d[:, 20], d[:, 21])
    nan_rows += int((~np.isfinite(c) | ~np.isfinite(phi)).sum())
    e = estimators(c, phi)
    cnt += np.bincount(bi, minlength=nb)
    for i in range(8):
        sums[:, i] += np.bincount(bi, weights=e[:, i], minlength=nb)
    print(f[-18:], len(d), "%.1fs" % (time.time() - t0), flush=True)
own = np.where(cnt[:, None] >= 2000, sums / np.maximum(cnt[:, None], 1), np.nan)
np.savez(OUT + r"\own_step.npz", own=own.reshape(2, 23, 8), cnt=cnt.reshape(2, 23), nrows=nrows, nan_rows=nan_rows)
print("full rows", nrows, "non-finite angles", nan_rows, "bins with own:", int((cnt >= 2000).sum()), "of", nb)
print("min count", cnt.min(), "time %.1f" % (time.time() - t0))
