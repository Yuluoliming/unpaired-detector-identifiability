import importlib.util, time, os, sys
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
spec = importlib.util.spec_from_file_location("u1", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u1_k5_recheck.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
K, R = M.K, M.R
sd, meta = M.load_cached("jpsi", "biased", "FSR")
cmap = R.cell_index_map(sd); reg = K.REF_STATES["jpsi"]["region"]
print("start", flush=True)
for c,(ie,ip) in enumerate(M.CELLS):
    idx = cmap[c]; n=int(idx.size)
    h, sw2 = K.hist_w(sd["m_reco"][idx], sd["w"][idx], reg)
    ws = K.window_stats(h, sw2, reg)
    fb = {m: K.fit_w(h, reg, m, "x", ws) for m in M.MODELS}
    need = any(fb[m].get("converged") for m in M.MODELS)
    print("%s n=%d n_eff=%.0f need=%s" % (R._cell_label(ie,ip), n, ws["n_eff"], need), flush=True)
    if not need: continue
    t0=time.time()
    acc,bm = M.bootstrap_errors(sd, idx, reg, 200, np.random.SeedSequence([M.SEED_BOOT,0,1,100*ie+ip]))
    print("   done %.2fs" % (time.time()-t0), flush=True)
print("ALL DONE", flush=True)
