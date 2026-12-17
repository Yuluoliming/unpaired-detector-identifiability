import importlib.util, time, json, os, sys
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
spec = importlib.util.spec_from_file_location("u1", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u1_k5_recheck.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
K, R = M.K, M.R
sd, meta = M.load_cached("jpsi", "biased", "FSR")
cmap = R.cell_index_map(sd)
spec_region = K.REF_STATES["jpsi"]["region"]
out = []
for c, (ie, ip) in enumerate(M.CELLS):
    idx = cmap[c]
    n = int(idx.size)
    if n < 500:
        out.append((R._cell_label(ie, ip), n, None)); continue
    t0 = time.time()
    acc, bm = M.bootstrap_errors(sd, idx, spec_region, 3, np.random.SeedSequence([M.SEED_BOOT, 0, 1, 100*ie+ip]))
    dt = (time.time()-t0)/3.0
    out.append((R._cell_label(ie, ip), n, round(dt,3)))
print(json.dumps(out))
