import json, os, numpy as np
HERE = "."
d = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
p = np.array(d["zero"]["pulls"], float)
base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
sig = np.array(base["sigma"], float)[:12]
th = np.array(base["par"], float)[:12]
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
names = list(d["names"])
w = p.std(axis=0, ddof=1)
pbar = p.mean(axis=0)
R = np.corrcoef(p.T)
print("N =", p.shape[0])
print("pull width      " + " ".join("%.2f" % v for v in w))
print("pull mean       " + " ".join("%+.2f" % v for v in pbar))
shrink = -(1 - (sig / PRIOR) ** 2) * th / sig
print("shrink predict  " + " ".join("%+.2f" % v for v in shrink))
print("mean/shrink     " + " ".join("%+.2f" % (pbar[i] / shrink[i]) if abs(shrink[i]) > 1e-3 else "   --" for i in range(12)))
N = p.shape[0]
e_raw = N * float(pbar @ np.linalg.solve(R, pbar))
q = p / w
qb = q.mean(axis=0)
e_q = N * float(qb @ np.linalg.solve(np.corrcoef(q.T), qb))
print("(e) as frozen   %.2f   (line 29.8)" % e_raw)
print("(e) in scatter  %.2f" % e_q)
print("q mean          " + " ".join("%+.2f" % v for v in qb))
print("share of theta in prior units " + " ".join("%.2f" % (abs(th[i]) / PRIOR[i]) for i in range(12)))
json.dump({"names": names, "width": w.tolist(), "mean": pbar.tolist(), "shrink": shrink.tolist(),
           "e_raw": e_raw, "e_scatter": e_q, "q_mean": qb.tolist(), "theta_over_prior": (th / PRIOR).tolist()},
          open(os.path.join(HERE, "kzero_diag.json"), "w", encoding="utf-8"), indent=1)
