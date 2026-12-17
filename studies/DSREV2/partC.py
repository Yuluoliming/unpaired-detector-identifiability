import os, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from common import *

t0 = time.time()
hw = HW["hw_J"]
F = lambda a: a.astype(np.float64)


def decay_point(pt1, phi1, pt2, phi2, q1, r1, r2, s1, s2, m, eta1, eta2):
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    ptp = np.hypot(px, py)
    det = np.sin(phi2 - phi1)
    valid = (np.abs(r1) < 50) & (np.abs(r2) < 50) & (s1 > 0) & (s1 < 10) & (s2 > 0) & (s2 < 10)
    ok = valid & (np.abs(det) > 1e-3) & (ptp > 0)
    dets = np.where(ok, det, 1.0)
    vx = (r1 * np.cos(phi2) - r2 * np.cos(phi1)) / dets
    vy = (r1 * np.sin(phi2) - r2 * np.sin(phi1)) / dets
    path1 = vx * np.cos(phi1) + vy * np.sin(phi1)
    path2 = vx * np.cos(phi2) + vy * np.sin(phi2)
    phi1v = np.where(ok, wrap(phi1 - q1 * KB * path1 / pt1), phi1)
    phi2v = np.where(ok, wrap(phi2 + q1 * KB * path2 / pt2), phi2)
    mc = np.where(ok, mass2(pt1, eta1, phi1v, pt2, eta2, phi2v), m)
    return dict(valid=valid, ok=ok, phi1v=phi1v, phi2v=phi2v, mc=mc, vx=vx, vy=vy, px=px, py=py, ptp=ptp)


T = {}
for t in "BC":
    d = np.load(OUT + "A_dxy_charm_%s.npz" % t)
    pt1, pt2 = F(d["pt1"]), F(d["pt2"])
    steps = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
    k = steps
    D = {n: d[n][k] for n in d.files}
    T[t] = D
VAR = ["same", "drop", "vtx", "vtxdrop", "rule"]
os_ = {v: np.zeros((10, 9216, 4, 8)) for v in VAR}
band = {v: np.zeros((10, 9216, 2)) for v in VAR}
npv = {v: 0 for v in VAR}
cnt = dict(pairs_read_in_the_J_range=0, pairs_with_a_decay_point=0, valid_not_ok_in_stored_wide_window=0)
Lpos = Lneg = 0
dphi_ok = []
extra = {"nearpar_os": np.zeros((10, 9216, 4, 8)), "nearpar_band": np.zeros((10, 9216, 2))}
phi_in_range = True
n_ok_total = 0; n_bigmove = 0; maxmove = 0.0
viol7 = 0


def addpairs(v, D, dp, mm, sel, use_v, fold):
    q1 = D["q1"].astype(np.int64)
    p1 = F(D["phi1"]); p2 = F(D["phi2"])
    if use_v:
        p1, p2 = dp["phi1v"], dp["phi2v"]
    e1, e2 = F(D["eta1"]), F(D["eta2"])
    fp = q1 > 0
    ep = np.where(fp, e1, e2)[sel]; fph = np.where(fp, p1, p2)[sel]
    em = np.where(fp, e2, e1)[sel]; fmh = np.where(fp, p2, p1)[sel]
    row, key = rowkey(ep, fph, em, fmh)
    assert row.min() >= 0 and row.max() <= 9215
    m = mm[sel]
    fill(os_[v], row, fold[sel], m, key, 1.0, hw, JP)
    x = m - JP["m0"]
    idx = fold[sel] * 9216 + row
    for b, (lo, hi) in enumerate([(-0.26, -0.17), (0.17, 0.26)]):
        kb = (x >= lo) & (x < hi)
        band[v][:, :, b] += np.bincount(idx[kb], minlength=92160).reshape(10, 9216)
    npv[v] += int(sel.sum())
    return row, key, m, fold[sel]


np_rows = []
for t in "BC":
    D = T[t]
    m = D["m"]  # stored (Form 2)
    f = lambda n: F(D[n])
    q1f = D["q1"].astype(np.float64)
    dp = decay_point(f("pt1"), f("phi1"), f("pt2"), f("phi2"), q1f, f("dxy1"), f("dxy2"), f("dxyErr1"), f("dxyErr2"), m, f("eta1"), f("eta2"))
    ok, valid, mc = dp["ok"], dp["valid"], dp["mc"]
    fold = D["entry"] % 10
    viol7 += int((((D["dxy1"] == -999) | (D["dxy2"] == -999)) & valid).sum())
    rd = (m >= 2.80) & (m < 3.40)
    cnt["pairs_read_in_the_J_range"] += int(rd.sum())
    cnt["pairs_with_a_decay_point"] += int((rd & ok).sum())
    cnt["valid_not_ok_in_stored_wide_window"] += int(((m >= 2.95) & (m < 3.25) & valid & ~ok).sum())
    rdv = (mc >= 2.80) & (mc < 3.40)
    spec = {"same": (m, rd, False), "drop": (m, rd & ok, False), "vtx": (mc, rdv, True),
            "vtxdrop": (mc, rdv & ok, True), "rule": (mc, rdv & valid, True)}
    for v, (mm, sel, use_v) in spec.items():
        addpairs(v, D, dp, mm, sel, use_v, fold)
    # near parallel direct recompute (check 2): steps, valid, not ok, stored m in read range, stored angles
    sel = rd & valid & ~ok
    q = D["q1"].astype(np.int64)
    fp = q > 0
    e1, e2 = F(D["eta1"]), F(D["eta2"]); p1, p2 = F(D["phi1"]), F(D["phi2"])
    row, key = rowkey(np.where(fp, e1, e2)[sel], np.where(fp, p1, p2)[sel], np.where(fp, e2, e1)[sel], np.where(fp, p2, p1)[sel])
    fill(extra["nearpar_os"], row, fold[sel], m[sel], key, 1.0, hw, JP)
    x = m[sel] - JP["m0"]
    idx = fold[sel] * 9216 + row
    for b, (lo, hi) in enumerate([(-0.26, -0.17), (0.17, 0.26)]):
        kb = (x >= lo) & (x < hi)
        extra["nearpar_band"][:, :, b] += np.bincount(idx[kb], minlength=92160).reshape(10, 9216)
    # check 4,5
    o = ok
    ptp = dp["ptp"][o]
    L = (dp["vx"][o] * dp["px"][o] + dp["vy"][o] * dp["py"][o]) / ptp
    Lpos += int((L > 0.5).sum()); Lneg += int((L < -0.5).sum())
    p1v, p2v = dp["phi1v"][o], dp["phi2v"][o]
    phi_in_range &= bool((p1v >= -PI).all() and (p1v < PI).all() and (p2v >= -PI).all() and (p2v < PI).all())
    mv = np.concatenate([np.abs(wrap(p1v - f("phi1")[o])), np.abs(wrap(p2v - f("phi2")[o]))])
    n_ok_total += len(mv); n_bigmove += int((mv >= 0.5).sum()); maxmove = max(maxmove, float(mv.max()))
    print(t, "done %.0fs" % (time.time() - t0), flush=True)

for v in VAR:
    np.savez(OUT + "C_J_%s.npz" % v, os=os_[v], band=band[v])
cnt["pairs_per_variant"] = npv
cnt = {"pairs_read_in_the_J_range": cnt["pairs_read_in_the_J_range"], "pairs_with_a_decay_point": cnt["pairs_with_a_decay_point"],
       "pairs_per_variant": npv, "valid_not_ok_in_stored_wide_window": cnt["valid_not_ok_in_stored_wide_window"]}
json.dump(cnt, open(OUT + "C_counts.json", "w"))

ch = {}
le = lambda a, b: bool((a <= b * (1 + 1e-12) + 1e-300).all())
ch["1"] = {}
for a in (0, 3):
    ch["1"]["a%d" % a] = dict(drop_le_same=le(os_["drop"][..., a], os_["same"][..., a]), vtxdrop_le_vtx=le(os_["vtxdrop"][..., a], os_["vtx"][..., a]),
                              vtxdrop_le_rule=le(os_["vtxdrop"][..., a], os_["rule"][..., a]), rule_le_vtx=le(os_["rule"][..., a], os_["vtx"][..., a]))
ch["1"]["bands"] = dict(drop_le_same=bool((band["drop"] <= band["same"]).all()), vtxdrop_le_vtx=bool((band["vtxdrop"] <= band["vtx"]).all()),
                        vtxdrop_le_rule=bool((band["vtxdrop"] <= band["rule"]).all()), rule_le_vtx=bool((band["rule"] <= band["vtx"]).all()))
ch["1"]["counts"] = dict(drop_le_same=npv["drop"] <= npv["same"], vtxdrop_le_vtx=npv["vtxdrop"] <= npv["vtx"], vtxdrop_le_rule=npv["vtxdrop"] <= npv["rule"], rule_le_vtx=npv["rule"] <= npv["vtx"])
diff = os_["rule"] - os_["vtxdrop"]
sc = max(np.abs(os_["rule"]).max(), 1e-300)
ch["2"] = dict(os_maxabsdiff_over_max=float(np.abs(diff - extra["nearpar_os"]).max() / sc),
               os_sum_rel=float(abs(diff.sum() - extra["nearpar_os"].sum()) / max(abs(extra["nearpar_os"].sum()), 1e-300)),
               band_exact=bool(np.array_equal(band["rule"] - band["vtxdrop"], extra["nearpar_band"])))
ch["3"] = {}
for v in VAR:
    b = band[v]
    ch["3"][v] = dict(nonneg_int=bool((b >= 0).all() and (b == np.round(b)).all()), sum=float(b.sum()))
ch["4"] = dict(Lpos_gt_0p5=Lpos, Lneg_lt_m0p5=Lneg, ratio=(Lpos / Lneg if Lneg else None))
ch["5"] = dict(phi_v_in_range=phi_in_range, max_move=maxmove, frac_move_lt_0p5=1 - n_bigmove / n_ok_total, n=n_ok_total)
ch["6"] = dict(same_eq_read=npv["same"] == cnt["pairs_read_in_the_J_range"], drop_eq_decaypoint=npv["drop"] == cnt["pairs_with_a_decay_point"])
ch["7"] = dict(violations=viol7)
json.dump(ch, open(OUT + "X_C_checks.json", "w"), indent=1)
print(json.dumps(cnt)); print(json.dumps(ch, indent=1)); print("C wall %.0fs" % (time.time() - t0))
