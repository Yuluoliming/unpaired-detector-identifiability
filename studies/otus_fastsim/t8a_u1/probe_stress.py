import importlib.util, time, os
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
spec = importlib.util.spec_from_file_location("u1", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u1_k5_recheck.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
K, R = M.K, M.R
sd, meta = M.load_cached("jpsi", "biased", "FSR")
cmap = R.cell_index_map(sd); reg = K.REF_STATES["jpsi"]["region"]
for c in (0,5,10,15):
    ie,ip = M.CELLS[c]; idx = cmap[c]
    t0=time.time(); acc,bm = M.bootstrap_errors(sd, idx, reg, 200, np.random.SeedSequence([M.SEED_BOOT,0,1,100*ie+ip])); dt=time.time()-t0
    print(R._cell_label(ie,ip), "n=%d"%idx.size, "200reps %.2fs"%dt, "inv", {m:(acc[m]["n_invalid"],acc[m]["n_degenerate"]) for m in M.MODELS})
