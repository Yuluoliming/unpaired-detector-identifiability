import sys, time, math
sys.path.insert(0, "code")
import numpy as np
import t4c_k6_common as K
import t4c_k6_run as R
import t8a_u1_k5_recheck as U

st, side, ie, ip = "jpsi", "FSR", 3, 1
sd, meta = U.load_cached(st, "biased", side)
cmap = R.cell_index_map(sd)
idx = cmap[U.CELLS.index((ie, ip))]
v = sd["m_reco"][idx]; w = sd["w"][idx]
spec = K.REF_STATES[st]["region"]
print("cell", st, side, ie, ip, "n", idx.size)
rng = np.random.default_rng(np.random.SeedSequence([U.SEED_BOOT, 0, 1, 100*ie+ip]))
for rep in range(5):
    t = time.time()
    mult = rng.poisson(1.0, size=idx.size).astype(np.float64)
    h, sw2 = K.hist_w(v, w*mult, spec)
    ws = K.window_stats(h, sw2, spec)
    row = ["rep%d sum_w=%.1f n_eff=%.0f" % (rep, ws["sum_w"], ws["n_eff"])]
    for m in U.MODELS:
        t2 = time.time()
        f = K.fit_w(h, spec, m, "probe", ws)
        row.append("%s %s %.2fs conv=%s sig=%s" % (m, f.get("fit_method"), time.time()-t2,
                   f.get("converged"), None if f.get("sigma") is None else round(f["sigma"],5)))
    print(" | ".join(row), "total %.1fs" % (time.time()-t), flush=True)
