
import csv, math, sys, statistics as st
def four(m, pt, y, phi):
    px = pt*math.cos(phi); py = pt*math.sin(phi)
    mt = math.sqrt(m*m + pt*pt)
    pz = mt*math.sinh(y)
    return (math.sqrt(m*m+pt*pt+pz*pz), px, py, pz)
def invmass(a,b):
    p = [a[i]+b[i] for i in range(4)]
    m2 = p[0]**2-p[1]**2-p[2]**2-p[3]**2
    return math.sqrt(max(m2,0.0))
for name in sys.argv[1:]:
    rows = list(csv.DictReader(open(name)))
    print("==", name, "rows", len(rows), "cols", len(rows[0]) if rows else 0)
    if not rows: continue
    ms = [float(r["onia_m"]) for r in rows]
    print(" onia_m mean %.5f std %.5f  min %.4f max %.4f" % (st.mean(ms), st.pstdev(ms), min(ms), max(ms)))
    dm, db, da = [], [], []
    npt = 0
    for r in rows:
        f = {k: float(r[k]) for k in r if k not in ("source",)}
        ob = four(f["onia_m"], f["onia_pt"], f["onia_y"], f["onia_phi"])
        b1 = four(f["b1_m"], f["b1_pt"], f["b1_y"], f["b1_phi"])
        b2 = four(f["b2_m"], f["b2_pt"], f["b2_y"], f["b2_phi"])
        a1 = four(f["a1_m"], f["a1_pt"], f["a1_y"], f["a1_phi"])
        a2 = four(f["a2_m"], f["a2_pt"], f["a2_y"], f["a2_phi"])
        dm.append(invmass(b1,b2) - f["onia_m"])
        db.append(sum(abs(b1[i]+b2[i]-ob[i]) for i in range(4)))
        da.append(invmass(a1,a2) - f["onia_m"])
        if abs(f["a1_pt"]-f["b1_pt"])>1e-6 or abs(f["a2_pt"]-f["b2_pt"])>1e-6: npt += 1
    print(" mass: b-pair - onia  mean %.2e max|.| %.2e ; momentum sum dev max %.2e ; a-pair - onia mean %.4f" % (st.mean(dm), max(abs(x) for x in dm), max(db), st.mean(da)))
    print(" frac muons with pT changed: %.3f" % (npt/len(rows)))
    w = set(r["weight"] for r in rows)
    print(" weights distinct:", len(w), list(sorted(w))[:3])
    ng1 = [int(r["ng1"]) for r in rows]; ng2 = [int(r["ng2"]) for r in rows]
    print(" ng1 dist", {k:ng1.count(k) for k in sorted(set(ng1))}, " ng2 dist", {k:ng2.count(k) for k in sorted(set(ng2))})
    extra = [int(r["n_extra_mu"]) for r in rows]; hc = [int(r["n_hard_cand"]) for r in rows]
    print(" n_extra_mu dist", {k:extra.count(k) for k in sorted(set(extra))}, " n_hard_cand", {k:hc.count(k) for k in sorted(set(hc))})
    pt = [float(r["onia_pt"]) for r in rows]
    print(" pT bins: [0,8)=%d [8,15)=%d [15,inf)=%d" % (sum(1 for x in pt if x<8), sum(1 for x in pt if 8<=x<15), sum(1 for x in pt if x>=15)))
    # photon-sum consistency: g_e >= sum of |p|? and ng vs nonzero
    incons = sum(1 for r in rows if (int(r["ng1"])>0) != (float(r["g1_e"])>0))
    print(" ng/g inconsistency:", incons)
    print(" first row:", {k:rows[0][k] for k in ["source","weight","onia_m","onia_pt","b1_pt","a1_pt","ng1","ng2","n_hard_cand"]})
