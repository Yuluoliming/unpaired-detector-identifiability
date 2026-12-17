import numpy as np, glob
files = sorted(glob.glob(r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz"))
tot = 0
for f in files:
    z = np.load(f)
    m = z["m"]
    tot += int(np.count_nonzero((m >= 2.55) & (m < 3.55)))
    z.close()
print("total jpsi window", tot)
z = np.load(files[0])
m = z["m"]
c = int(np.count_nonzero((m >= 2.55) & (m < 3.55)))
print("shard0 count", c, "len", m.size)
idx = np.flatnonzero((m >= 2.55) & (m < 3.55))[:5000]
print("direct pick m range", m[idx[:5]], m[idx[-3:]])
rng = np.random.default_rng(np.random.SeedSequence([20261105, 0]))
sel = np.sort(rng.choice(6_997_368, size=5000, replace=False))
print("drawn global idx", sel[:5], sel[-3:])
sub = m[sel]  # NOTE: global indices are NOT shard-0 indices
print("shard0 m at global idx range", sub.min(), sub.max())
