import time, numpy as np, glob
t0 = time.time()
files = sorted(glob.glob(r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz"))
print("shards", len(files))
e1 = np.arange(2.5, 12.0001, 0.005)
e2 = np.arange(60.0, 120.0001, 0.25)
c1 = np.zeros(len(e1) - 1, dtype=np.int64)
c2 = np.zeros(len(e2) - 1, dtype=np.int64)
n = 0
t1 = time.time()
for f in files[:2]:
    with np.load(f) as d:
        m = d["m"]
    n += m.size
    c1 += np.histogram(m, bins=e1)[0]
    c2 += np.histogram(m, bins=e2)[0]
print("2 shards pairs", n, "read+hist s", round(time.time() - t1, 2))
print("bin1 max", c1.max(), "bin2 max", c2.max())
print("frac in 2.5-12", c1.sum() / n, "in 60-120", c2.sum() / n)
print("total s", round(time.time() - t0, 2))
