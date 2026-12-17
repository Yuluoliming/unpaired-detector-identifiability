import sys, time
sys.path.insert(0, "code")
import numpy as np
import t4c_k6_common as K
import t4c_k6_run as R
import t8a_u1_k5_recheck as U

for st, side, ie, ip in [("ups1s","noFSR",1,2), ("ups1s","noFSR",2,3), ("ups1s","FSR",1,2)]:
    sd, meta = U.load_cached(st, "biased", side)
    cmap = R.cell_index_map(sd)
    idx = cmap[U.CELLS.index((ie, ip))]
    v = sd["m_reco"][idx]; w = sd["w"][idx]
    spec = K.REF_STATES[st]["region"]
    h, sw2 = K.hist_w(v, w, spec); ws = K.window_stats(h, sw2, spec)
    print(st, side, ie, ip, "n=%d sum_w=%.1f n_eff=%.0f" % (idx.size, ws["sum_w"], ws["n_eff"]), flush=True)
    rng = np.random.default_rng(np.random.SeedSequence([U.SEED_BOOT, 2, 0 if side=="noFSR" else 1, 100*ie+ip]))
    for rep in range(3):
        mult = rng.poisson(1.0, size=idx.size).astype(np.float64)
        h, sw2 = K.hist_w(v, w*mult, spec); ws = K.window_stats(h, sw2, spec)
        for m in U.MODELS:
            t = time.time()
            f = K.fit_w(h, spec, m, "probe", ws)
            print("   rep%d %s sum_w=%.0f %s %.2fs conv=%s %s" % (rep, m, ws["sum_w"], f.get("fit_method"), time.time()-t, f.get("converged"), (f.get("error") or "")[:60]), flush=True)
