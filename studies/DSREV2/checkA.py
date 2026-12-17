import os, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from common import OUT, M2

import importlib.util
spec = importlib.util.spec_from_file_location("pA", OUT + "partA.py")
# reuse mass functions without running main
src = open(OUT + "partA.py").read().split("MU = [")[0]
ns = {}
exec(src, ns)
mass1, mass2 = ns["mass1"], ns["mass2"]
cnt = json.load(open(OUT + "A_counts.json"))
res = {}
R = {"charm": (2.6, 4.1), "upsilon": (8.5, 11.5), "z": (60.0, 120.0)}


def f64(a):
    return a.astype(np.float64)


for t in "BC":
    c = cnt[t]
    A1 = np.load(OUT + "A_pairs_dm%s.npz" % t)
    r = {}
    tabs = {"A1": A1}
    for k in R:
        tabs[k] = np.load(OUT + "A_dxy_%s_%s.npz" % (k, t))
    # 1
    r["1"] = {}
    for n, d in tabs.items():
        e = d["entry"]
        r["1"][n] = bool((np.diff(e) > 0).all() and e.min() >= 0 and e.max() < c["events"])
    # 2
    q1, q2 = A1["q1"].astype(int), A1["q2"].astype(int)
    r["2"] = bool((np.abs(q1) == 1).all() and (np.abs(q2) == 1).all() and (A1["os"] == (q1 != q2)).all())
    # 3 and 4
    def acc(d, two):
        a = (f64(d["pt1"]) > 3.5) & (f64(d["pt2"]) > 3.5) & (np.abs(f64(d["eta1"])) < 2.4) & (np.abs(f64(d["eta2"])) < 2.4)
        return a
    r["3"] = {}; r["4"] = {}
    for n, d in tabs.items():
        args = [f64(d[x]) for x in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")]
        m = d["m"]
        a1, a2 = mass1(*args), mass2(*args)
        r["3"][n] = dict(rel_form1=float(np.max(np.abs(a1 - m) / m)), rel_form2=float(np.max(np.abs(a2 - m) / m)))
        ok = acc(d, 0).all()
        if n == "A1":
            lo, hi = 60, 120
            ok &= bool(((m >= lo) & (m < hi)).all())
            ok &= bool((q1 * q2 != 0).all())
        else:
            lo, hi = R[n]
            ok &= bool(((m >= lo) & (m < hi)).all())
        r["4"][n] = bool(ok)
    # 5
    z = tabs["z"]
    k = A1["os"]
    same = True
    for nm in ("pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "dz1", "dz2", "run", "entry"):
        same &= bool(np.array_equal(A1[nm][k], z[nm]))
    same &= bool(np.array_equal(A1["q1"][k], z["q1"]))
    r["5"] = dict(rows_identical=same, mass_maxrel=float(np.max(np.abs(A1["m"][k] - z["m"]) / z["m"])),
                  pairs_z=c["pairs"]["z"], n_os=int(k.sum()), os60=c["opposite_sign_60_120"], ss60=c["same_sign_60_120"], n_ss=int((~k).sum()),
                  ok=(c["pairs"]["z"] == int(k.sum()) == c["opposite_sign_60_120"]) and c["same_sign_60_120"] == int((~k).sum()))
    # 6
    ec, eu, ez = tabs["charm"]["entry"], tabs["upsilon"]["entry"], tabs["z"]["entry"]
    r["6"] = dict(charm_upsilon=int(np.intersect1d(ec, eu).size), charm_z=int(np.intersect1d(ec, ez).size), upsilon_z=int(np.intersect1d(eu, ez).size))
    # 7
    r["7"] = {}
    for n, d in tabs.items():
        v = 0
        for i in "12":
            v += int(((d["dxy" + i] == -999) != (d["dxyErr" + i] == -999)).sum())
        r["7"][n] = v
    # 8
    r["8"] = {n: int(sum(np.isnan(d[x]).sum() for x in ("m", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2"))) for n, d in tabs.items()}
    # 9
    r["9"] = bool(c["in_acceptance"] >= c["opposite_sign_in_acceptance"] >= c["pairs"]["charm"])
    res[t] = r
json.dump(res, open(OUT + "X_A_checks.json", "w"), indent=1)
print(json.dumps(res, indent=1))
