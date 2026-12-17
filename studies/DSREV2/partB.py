import os, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from common import *

t0 = time.time()
hw = HW["hw_Z"]
D = {t: np.load(OUT + "A_pairs_dm%s.npz" % t) for t in "BC"}


def has_ip(dxy, err):
    dxy = dxy.astype(np.float64); err = err.astype(np.float64)
    return (np.abs(dxy) < 50) & (err > 0) & (err < 10)


def sel_for(d, variant):
    m = d["m"]
    k = (m >= 77) & (m < 105)
    if variant in ("glob", "globdxy"):
        k &= has_ip(d["dxy1"], d["dxyErr1"]) & has_ip(d["dxy2"], d["dxyErr2"])
    if variant == "globdxy":
        k &= (np.abs(d["dxy1"].astype(np.float64)) < 0.05) & (np.abs(d["dxy2"].astype(np.float64)) < 0.05)
    return k


rep = []
counts = {}
checks = {}
res = {}
for variant in ("same", "glob", "globdxy"):
    os_ = np.zeros((10, 9216, 4, 8)); ss = np.zeros((10, 9216, 4, 8))
    nos = nss = 0
    direct_os = direct_ss = 0.0
    side = dict(os=[], ss=[])
    ctrl = np.zeros((2, 10, 9216))  # window0 a=0,a=4 no fold: [os/ss]
    for t in "BC":
        d = D[t]
        k = sel_for(d, variant)
        m = d["m"][k]
        osm = d["os"][k]
        pt1 = d["pt1"][k]; q1 = d["q1"][k].astype(np.int64)
        e1 = d["eta1"][k].astype(np.float64); e2 = d["eta2"][k].astype(np.float64)
        f1 = d["phi1"][k].astype(np.float64); f2 = d["phi2"][k].astype(np.float64)
        fold = d["entry"][k] % 10
        # opposite sign
        o = osm
        first_plus = q1[o] > 0
        ep = np.where(first_plus, e1[o], e2[o]); fp = np.where(first_plus, f1[o], f2[o])
        em = np.where(first_plus, e2[o], e1[o]); fm = np.where(first_plus, f2[o], f1[o])
        row, key = rowkey(ep, fp, em, fm)
        assert row.min() >= 0 and row.max() <= 9215 and fold.min() >= 0 and fold.max() <= 9
        fill(os_, row, fold[o], m[o], key, 1.0, hw, ZP)
        nos += int(o.sum())
        direct_os += soft(m[o], 81.0, 101.0, 0.25).sum()
        # independent window0 recomputation without fold
        s0 = soft(m[o], 81.0, 101.0, 0.25)
        ctrl[0, 0] += np.bincount(row, weights=s0, minlength=9216)[:9216] if False else 0
        res.setdefault((variant, "os_rows"), []).append((row, m[o], s0))
        # same sign
        n = ~osm
        row1, key1 = rowkey(e1[n], f1[n], e2[n], f2[n])
        row2, key2 = rowkey(e2[n], f2[n], e1[n], f1[n])
        fill(ss, row1, fold[n], m[n], key1, 0.5, hw, ZP)
        fill(ss, row2, fold[n], m[n], key2, 0.5, hw, ZP)
        nss += int(n.sum())
        direct_ss += 2 * (0.5 * soft(m[n], 81.0, 101.0, 0.25)).sum()
        res.setdefault((variant, "ss_rows"), []).append((row1, row2, m[n]))
    np.savez(OUT + "B_Z_%s.npz" % variant, os=os_, ss=ss, band=np.zeros((10, 9216, 2)))
    counts[variant] = {"opposite_sign": nos, "same_sign": nss}
    c = {}
    c["1_nonneg_and_s2_le_s"] = bool((os_[..., 0] >= 0).all() and (os_[..., 3] >= 0).all() and (ss[..., 0] >= 0).all() and (ss[..., 3] >= 0).all()
                                    and (os_[..., 3] <= os_[..., 0] * (1 + 1e-12) + 1e-300).all()
                                    and (ss[..., 3] <= 0.5 * ss[..., 0] * (1 + 1e-12) + 1e-300).all())
    c["3_ss_swap_sum_relerr"] = abs(ss[:, :, 0, 0].sum() - direct_ss) / direct_ss
    c["4_os_sum_relerr"] = abs(os_[:, :, 0, 0].sum() - direct_os) / direct_os
    # 5: no-fold recomputation window 0, a=0 and a=4
    r5 = 0.0
    tot0 = np.zeros(9216); tot4 = np.zeros(9216)
    for row, m_, s0 in res[(variant, "os_rows")]:
        tot0 += np.bincount(row, weights=s0, minlength=9216)
        tot4 += np.bincount(row, weights=s0 * s0 * (m_ - ZP["m0"]), minlength=9216)
    for row1, row2, m_ in res[(variant, "ss_rows")]:
        pass
    r5 = max(np.abs(os_[:, :, 0, 0].sum(0) - tot0).max() / tot0.max(), np.abs(os_[:, :, 0, 4].sum(0) - tot4).max() / np.abs(tot4).max())
    c["5_row_in_range_and_fold_sum_relerr"] = r5
    # 6: NaN groups
    rr = np.arange(9216)
    jbm = rr % 12; iem = (rr // 12) % 8; jbp = (rr // 96) % 12; iep = rr // 1152
    keys = (iep * 8 + iem) * 12 + ((jbm - jbp) % 12)
    c["6"] = {}
    for wi in (1, 2, 3):
        nanrows = ~np.isfinite(hw[wi - 1][keys])
        c["6"]["w%d_nan_rows" % wi] = int(nanrows.sum())
        c["6"]["w%d_os_exact_zero" % wi] = bool((os_[:, nanrows, wi, :] == 0).all())
        c["6"]["w%d_ss_exact_zero" % wi] = bool((ss[:, nanrows, wi, :] == 0).all())
        c["6"]["w%d_os_nonzero_rows_exist" % wi] = bool((os_[:, ~nanrows, wi, 0] > 0).any())
    c["6"]["w0_nonzero_in_nan_rows_of_w2"] = bool((os_[:, ~np.isfinite(hw[1][keys]), 0, 0] > 0).any())
    checks[variant] = c
    for k_ in list(res):
        if k_[0] == variant:
            del res[k_]
    print(variant, counts[variant], "%.0fs" % (time.time() - t0), flush=True)
    globals().setdefault("arr", {})[variant] = (os_[..., 0].copy(), os_[..., 3].copy(), ss[..., 0].copy(), ss[..., 3].copy())

nest = {}
a = arr
for nm, (hi_, lo_) in {"glob<=same": ("same", "glob"), "globdxy<=glob": ("glob", "globdxy")}.items():
    ok = True
    for i in range(4):
        ok &= bool((a[lo_][i] <= a[hi_][i] * (1 + 1e-12) + 1e-300).all())
    nest[nm] = ok
cn = counts
nest["counts_nested"] = all(cn["globdxy"][k] <= cn["glob"][k] <= cn["same"][k] for k in ("opposite_sign", "same_sign"))
# check 7
n7 = 0
for t in "BC":
    d = D[t]; n7 += int(((d["m"] >= 77) & (d["m"] < 105) & d["os"]).sum())
checks["7_count_same_os_equals_A1"] = (counts["same"]["opposite_sign"], n7, counts["same"]["opposite_sign"] == n7)
checks["2_nesting"] = nest
json.dump(counts, open(OUT + "B_counts.json", "w"))
json.dump(checks, open(OUT + "X_B_checks.json", "w"), indent=1, default=str)
print(json.dumps(checks, indent=1, default=str))
print("B wall %.0fs" % (time.time() - t0))
