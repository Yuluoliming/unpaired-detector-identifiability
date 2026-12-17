import importlib.util, time, json, os
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
spec = importlib.util.spec_from_file_location("u1", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u1_k5_recheck.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
K, R = M.K, M.R
sd, meta = M.load_cached("jpsi", "biased", "FSR")
cmap = R.cell_index_map(sd)
reg = K.REF_STATES["jpsi"]["region"]
out=[]
for c,(ie,ip) in enumerate(M.CELLS):
    idx=cmap[c]; n=int(idx.size)
    if n>=500 or n<150: continue
    blk = M.cell_blocks(sd, reg)  # not needed
    h, sw2 = K.hist_w(sd["m_reco"][idx], sd["w"][idx], reg)
    ws = K.window_stats(h, sw2, reg)
    t0=time.time(); acc,bm = M.bootstrap_errors(sd, idx, reg, 1, np.random.SeedSequence([1,2,3,4])); dt=time.time()-t0
    fb = {m: K.fit_w(h, reg, m, "x", ws) for m in M.MODELS}
    out.append(dict(cell=R._cell_label(ie,ip), n=n, sum_w=ws["sum_w"], n_eff=ws["n_eff"], boot_1rep_s=round(dt,2),
                    conv={m:(bool(fb[m].get("converged")), fb[m].get("error") or fb[m].get("status")) for m in M.MODELS}))
print(json.dumps(out,indent=1,default=str))
