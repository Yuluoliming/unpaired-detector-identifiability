# -*- coding: utf-8 -*-
"""S7: KE8 and the tables (a)(b)(c) of the X events (probe; CPU; data only) -> ev_extra.json"""
import json
from ev_common import *  # noqa
import gt_common as G  # noqa: E402

D = XDIR
T = {k: np.concatenate([np.load(os.path.join(D, "Xev_%s.npz" % t))[k] for t in "BC"]) for k in np.load(os.path.join(D, "Xev_B.npz")).files}
rep = {"label": "probe; data only; exploratory"}
# KE8
ke = {}
for r, nm, rng in ((0, "Z", "z"), (1, "J", "charm")):
    n = 0
    for t in "BC":
        with np.load(os.path.join(D, "X_%s_%s.npz" % (rng, t))) as d:
            m = np.asarray(d["m"]).astype(np.float64); o = np.asarray(d["os"]).astype(bool)
            s = o & (m >= 81) & (m < 101) if r == 0 else o & (m >= 2.95) & (m < 3.25) & (np.minimum(d["pt1"].astype(float), d["pt2"].astype(float)) >= 8) & (np.maximum(d["pt1"].astype(float), d["pt2"].astype(float)) >= 13)
            n += int(s.sum())
    ke[nm] = {"X_files": n, "ev_extra": int((T["rng"] == r).sum()), "pass": n == int((T["rng"] == r).sum())}
rep["KE8"] = ke
cls = np.where(T["dr"] < 0.1, 0, np.where(T["dr"] < 0.5, 1, 2)); CN = "ABC"
# (a), (b)
rep["a"], rep["b"] = {}, {}
Mz = []
for t in "BC":
    with np.load("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm%s.npz" % t) as d:
        m = d["m"].astype(float); ok = G.has_ip(d["dxy1"].astype(float), d["dxy2"].astype(float), d["dxyErr1"].astype(float), d["dxyErr2"].astype(float))
        Mz.append(d["npvs"][np.asarray(d["os"]).astype(bool) & ok & (m >= 81) & (m < 101)])
Mz = np.concatenate(Mz); Mj = np.concatenate([np.load(os.path.join(D, "Mj_npvs_%s.npz" % t))["npvs"] for t in "BC"])
for r, nm in ((0, "Z"), (1, "J")):
    s0 = T["rng"] == r
    rep["a"][nm] = {}
    for c in range(3):
        s = s0 & (cls == c)
        rep["a"][nm][CN[c]] = {"events": int(s.sum()), "share_ip": float(T["xip"][s].mean()), "share_acc": float(T["xacc"][s].mean()), "median_pt": float(np.median(T["xpt"][s])), "share_nextra_ge2": float((T["nextra"][s] >= 2).mean())}
    M = Mz if r == 0 else Mj
    b = {"M": [float(M.mean()), float(np.median(M)), int(M.size)], "X": [float(T["npvs"][s0].mean()), float(np.median(T["npvs"][s0])), int(s0.sum())]}
    for c in range(3):
        s = s0 & (cls == c); b["X_" + CN[c]] = [float(T["npvs"][s].mean()), float(np.median(T["npvs"][s])), int(s.sum())]
    rep["b"][nm] = b
# (c)
rng_ = np.random.default_rng(20261210)
def hw(x): q = np.quantile(x, [0.158655, 0.5, 0.841345]); return 0.5 * (q[2] - q[0])
def stat(x):
    x = np.asarray(x, float)
    if x.size < 20: return {"n": int(x.size)}
    bs = [hw(x[rng_.integers(0, x.size, x.size)]) for _ in range(200)]
    return {"n": int(x.size), "halfwidth": float(hw(x)), "err": float(np.std(bs, ddof=1)), "rms": float(x.std()), "median": float(np.median(x))}
def mz_M():
    out = []
    for t in "BC":
        with np.load("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm%s.npz" % t) as d:
            m = d["m"].astype(float); ok = G.has_ip(d["dxy1"].astype(float), d["dxy2"].astype(float), d["dxyErr1"].astype(float), d["dxyErr2"].astype(float))
            s = np.asarray(d["os"]).astype(bool) & ok & (m >= 81) & (m < 101)
            out.append(np.stack([m[s], d["eta1"][s].astype(float), d["eta2"][s].astype(float), d["pt1"][s].astype(float), d["pt2"][s].astype(float)]))
    return np.concatenate(out, axis=1)
def mj_M():
    out = []
    for t in "BC":
        with np.load("D:/otus_program_data/dimuon_dxy_v1/charm_%s.npz" % t) as d:
            m, p1, p2 = d["m"].astype(float), d["pt1"].astype(float), d["pt2"].astype(float)
            ok = G.has_ip(d["dxy1"].astype(float), d["dxy2"].astype(float), d["dxyErr1"].astype(float), d["dxyErr2"].astype(float))
            s = ok & (m >= 2.95) & (m < 3.25) & (np.minimum(p1, p2) >= 8) & (np.maximum(p1, p2) >= 13)
            out.append(np.stack([m[s], d["eta1"][s].astype(float), d["eta2"][s].astype(float), p1[s], p2[s]]))
    return np.concatenate(out, axis=1)
rep["c"] = {}
for r, nm, M in ((0, "Z", mz_M()), (1, "J", mj_M())):
    X = np.stack([T[k][T["rng"] == r] for k in ("m", "eta1", "eta2", "pt1", "pt2")]); xc = cls[T["rng"] == r]
    def subsets(A, cl=None):
        m, e1, e2, p1, p2 = A
        d = {"all": np.ones(m.size, bool)}
        if r == 0:
            d["both_|eta|<1.2"] = (np.abs(e1) < 1.2) & (np.abs(e2) < 1.2); d["both_pt>30"] = (p1 > 30) & (p2 > 30)
        else:
            me = 0.5 * (np.abs(e1) + np.abs(e2)); d["mean_|eta|<1.2"] = me < 1.2; d["mean_|eta|>=1.2"] = me >= 1.2
        return d
    rep["c"][nm] = {}
    sm = subsets(M)
    for sn, s in sm.items():
        rep["c"][nm][sn] = {"M": stat(M[0][s])}
    for c in (None, 0, 1, 2):
        A = X if c is None else X[:, xc == c]
        for sn, s in subsets(A).items():
            rep["c"][nm][sn]["X" if c is None else "X_" + CN[c]] = stat(A[0][s])
json.dump(rep, open(os.path.join(HERE, "ev_extra.json"), "w"), indent=1)
print(json.dumps(rep["KE8"]))
for k in ("a", "b"):
    print(k); print(json.dumps(rep[k], indent=0)[:3500])
for nm in rep["c"]:
    for sn, d in rep["c"][nm].items():
        print(nm, sn, " | ".join("%s n=%d hw=%.5g±%.2g rms=%.4g" % (k, v["n"], v.get("halfwidth", float("nan")), v.get("err", float("nan")), v.get("rms", float("nan"))) for k, v in d.items()))
