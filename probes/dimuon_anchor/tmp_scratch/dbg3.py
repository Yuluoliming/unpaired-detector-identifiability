import numpy as np, glob
from pathlib import Path
files = sorted(glob.glob(r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz"))
WINDOWS = (("jpsi", 2.55, 3.55, 150000), ("psi2s", 3.55, 4.10, 80000), ("ups1s", 9.00, 9.92, 120000))
counts, per_shard = {}, []
for name, *_ in WINDOWS: counts[name] = 0
per_shard = []
for f in files:
    z = np.load(f); m = z["m"]; row = {}
    for name, lo, hi, q in WINDOWS:
        row[name] = int(np.count_nonzero((m >= lo) & (m < hi)))
        counts[name] += row[name]
    per_shard.append(row); z.close()
print("counts", counts)
picks = {}
for i, (name, lo, hi, q) in enumerate(WINDOWS):
    rng = np.random.default_rng(np.random.SeedSequence([20261105, i]))
    picks[name] = np.sort(rng.choice(counts[name], size=min(q, counts[name]), replace=False))
running = {name: 0 for name, *_ in WINDOWS}
for path, row in list(zip(files, per_shard))[:2]:
    z = np.load(path)
    for name, lo_, hi_, q in WINDOWS:
        lo = running[name]; hi = lo + row[name]; g = picks[name]
        sel = g[(g >= lo) & (g < hi)] - lo
        if sel.size:
            mv = z["m"][sel]
            print(path[-9:], name, "n", sel.size, "m range", mv.min(), mv.max())
        running[name] = hi
    z.close()
