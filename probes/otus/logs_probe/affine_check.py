import sys, json
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc
for s in ("jpsi","upsilon1s","z"):
    splits = bc.load_splits(s)
    tr, te = splits["train"], splits["test"]
    x = np.column_stack([tr["reco"], np.ones(len(tr["reco"]))])
    sol, *_ = np.linalg.lstsq(x, tr["truth"], rcond=None)
    A, c = sol[:-1], sol[-1]
    pred = te["reco"] @ A + c
    tm, rm, pm = bc.mass_of(te["truth"]), bc.mass_of(te["reco"]), bc.mass_of(pred)
    # floor from two halves of truth
    rng=np.random.default_rng(0); order=rng.permutation(len(tm)); h=len(tm)//2
    fl=bc.w1_1d(tm[order[:h]], tm[order[h:2*h]])
    print(s, "n", len(tm))
    print("  mass mean truth/reco/pred:", [round(float(np.nanmean(v)),4) for v in (tm,rm,pm)])
    print("  robust hw truth/reco/pred:", [round(float(bc.robust_half_width(v)),4) for v in (tm,rm,pm)])
    print("  W1(truth,reco)=%.4f W1(truth,pred)=%.4f floor=%.4f KS(reco)=%.4f KS(pred)=%.4f"%(
        bc.w1_1d(rm,tm), bc.w1_1d(pm,tm), fl, bc.ks_1d(rm,tm), bc.ks_1d(pm,tm)))
    print("  ||A-I||_F:", round(float(np.linalg.norm(A-np.eye(8))),4), "diag A:", np.round(np.diag(A),4))
    # per-coordinate identity vs pred normalized error
    sc = bc.truth_scale(te["truth"])
    e_id = np.sqrt((((te["reco"]-te["truth"])/sc)**2).mean(0))
    e_pr = np.sqrt((((pred-te["truth"])/sc)**2).mean(0))
    print("  coord identity err:", np.round(e_id,4))
    print("  coord pred err   :", np.round(e_pr,4))
