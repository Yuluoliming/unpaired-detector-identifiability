import sys
import os
import glob
import time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
DATADIR = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")

MASS_LO = 2.60
BINW = 0.0005
NBIN = 1900

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
GOOD_REGIONS = [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]

SB_L = 200            # left sideband bins [200, 600)
SB_L_HI = 600
SB_R = 1400           # right sideband bins [1400, 1800)
SB_R_HI = 1800
WIN_LO = 700          # signal window bins [700, 1300)
WIN_HI = 1300
WIN_X0 = 2.95         # left x edge of the signal window

SEED = 20261120
NTOY = 200


# ---------------------------------------------------------------- R5
def r5(hist):
    """hist: ndarray with shape (..., 1900).
    Returns (width, location, T) each of shape hist.shape[:-1]."""
    side_left = hist[..., SB_L:SB_L_HI].mean(axis=-1)     # per-bin counts at 2.80
    side_right = hist[..., SB_R:SB_R_HI].mean(axis=-1)    # per-bin counts at 3.40
    slope = (side_right - side_left) / (3.40 - 2.80)
    j = np.arange(WIN_HI - WIN_LO, dtype=np.float64)
    centers = MASS_LO + BINW * (j + WIN_LO + 0.5)
    bkg = side_left[..., None] + slope[..., None] * (centers - 2.80)
    s = hist[..., WIN_LO:WIN_HI] - bkg
    cum = np.cumsum(s, axis=-1)
    T = cum[..., -1]
    nb = WIN_HI - WIN_LO

    def q(p):
        t = p * T
        ge = cum >= t[..., None]
        k = np.argmax(ge, axis=-1)
        k = np.where(ge.any(axis=-1), k, nb - 1)
        kidx = k[..., None]
        sk = np.take_along_axis(s, kidx, axis=-1)[..., 0]
        cm1 = np.take_along_axis(cum, kidx, axis=-1)[..., 0] - sk
        safe = np.where(sk > 0, sk, 1.0)
        frac = np.where(sk > 0, (t - cm1) / safe, 0.0)
        return WIN_X0 + BINW * (k + frac)

    q16, q50, q84 = q(0.16), q(0.50), q(0.84)
    width = (q84 - q16) / 2.0
    return width, q50, T


def unaligned_diffs(hist):
    w2, q2, _ = r5(hist[0])
    w3, q3, _ = r5(hist[1])
    return (w3 / w2 - 1.0) * 100.0, q3 - q2


def aligned_diffs(ref_hist, test_hist, w2, w3):
    """ref_hist, test_hist: (nlay, 1900). T's are fixed at the central values."""
    hl = ref_hist.sum(axis=0)
    ww = w2 / w3
    ht = (test_hist * ww[:, None]).sum(axis=0)
    w_ref, q_ref, _ = r5(hl[None, :])
    w_tst, q_tst, _ = r5(ht[None, :])
    return (w_tst[0] / w_ref[0] - 1.0) * 100.0, q_tst[0] - q_ref[0]


def verdict(x, sd, size):
    hw = 2.968 * np.abs(sd)
    if np.abs(x) > hw and np.abs(x) > size:
        return "different"
    if np.abs(x) + hw < size:
        return "same"
    return "undetermined"


def fmt(x):
    return format(x, ".6g")


# ---------------------------------------------------------------- load
t0 = time.time()
files = sorted(glob.glob(os.path.join(DATADIR, "part-*.npz")))
print("part files found: " + str(len(files)))
assert len(files) == 19, "expected 19 part files"
sys.stdout.flush()

cols = {k: [] for k in ("region", "bin", "pt1", "pt2", "nmuon", "event_id")}
n_raw = 0
n_region = 0

for fi, fpath in enumerate(files):
    with np.load(fpath) as d:
        pt1 = d["pt1"].astype(np.float64)
        pt2 = d["pt2"].astype(np.float64)
        eta1 = np.abs(d["eta1"].astype(np.float64))
        eta2 = np.abs(d["eta2"].astype(np.float64))
        m = d["m"].astype(np.float64)
        nm = d["nMuon"].astype(np.int64)
        ev = d["event_id"].astype(np.int64)
    n_raw += pt1.size

    # R1
    ok = (pt1 > 3.5) & (pt2 > 3.5) & (eta1 < 2.4) & (eta2 < 2.4)
    pt1, pt2, eta1, eta2, m, nm, ev = (pt1[ok], pt2[ok], eta1[ok], eta2[ok], m[ok], nm[ok], ev[ok])
    del ok

    pta = 0.5 * (pt1 + pt2)
    etaa = 0.5 * (eta1 + eta2)
    ei = np.searchsorted(ETA_EDGES, etaa, side="right") - 1
    pi = np.searchsorted(PT_EDGES, pta, side="right") - 1
    del pta, etaa
    ok = (ei >= 0) & (ei <= 3) & (pi >= 0) & (pi <= 4)
    region = ei[ok] * 5 + pi[ok]
    n_region += region.size
    pt1, pt2, m, nm, ev = pt1[ok], pt2[ok], m[ok], nm[ok], ev[ok]
    del ok, ei, pi

    # R2
    bk = np.floor((m - MASS_LO) / BINW)
    ok = (bk >= 0) & (bk <= NBIN - 1)
    region, bk, pt1, pt2, nm, ev = region[ok], bk[ok].astype(np.int64), pt1[ok], pt2[ok], nm[ok], ev[ok]
    del ok, m

    # R3
    infl = np.isin(region, GOOD_REGIONS)
    cols["region"].append(region[infl])
    cols["bin"].append(bk[infl])
    cols["pt1"].append(pt1[infl])
    cols["pt2"].append(pt2[infl])
    cols["nmuon"].append(nm[infl])
    cols["event_id"].append(ev[infl])
    print("file " + str(fi) + " done, records passing R1: " + str(n_region) + ", elapsed " + str(round(time.time() - t0, 1)) + " s")
    sys.stdout.flush()
    del pt1, pt2, eta1, eta2, nm, ev, region, bk, infl

region = np.concatenate(cols["region"])
binc = np.concatenate(cols["bin"])
pt1 = np.concatenate(cols["pt1"])
pt2 = np.concatenate(cols["pt2"])
nmuon = np.concatenate(cols["nmuon"])
evid = np.concatenate(cols["event_id"])
del cols
sys.stdout.flush()

n_sel = region.size
n_events = np.unique(evid).size

# R4: multiplicity of each selected event
_, inv = np.unique(evid, return_inverse=True)
mult = np.bincount(inv)[inv]
del inv

is_n2 = nmuon == 2
is_n3p1 = (nmuon >= 3) & (mult == 1)
hard = np.maximum(pt1, pt2)
soft = np.minimum(pt1, pt2)
in_win = (binc >= WIN_LO) & (binc < WIN_HI)

print("")
print("(i)")
print("selected records: " + str(n_sel))
print("distinct events: " + str(n_events))
print("N2 records: " + str(int(is_n2.sum())))
print("N3p1 records: " + str(int(is_n3p1.sum())))
print("other selected (not N2): " + str(int((~is_n2).sum())))
print("load + presort time: " + str(round(time.time() - t0, 1)) + " s")
print("")
sys.stdout.flush()


def hist_ref(sel):
    return np.bincount(binc[sel], minlength=NBIN).astype(np.float64)


# ---------------------------------------------------------------- per region
results = {}
print("(ii)")
print("columns: region | n (layers per axis) | T_N2 | T_N3p1 | unaligned dWd (%) +- err | unaligned dpos +- err | aligned dWd +- err | aligned dpos +- err | verdict width | verdict pos | layers total | layers used | retN2 | retN3p1")
print("")

for rr in range(12):
    r = GOOD_REGIONS[rr]
    reg_sel = region == r
    reg_n2 = reg_sel & is_n2
    reg_n3 = reg_sel & is_n3p1

    h2 = hist_ref(reg_n2)
    h3 = hist_ref(reg_n3)
    w2 = r5(h2[None, :])
    w3 = r5(h3[None, :])
    T_n2 = w2[2][0]
    T_n3 = w3[2][0]
    und = unaligned_diffs(np.stack([h2, h3]))

    # ---- R7: layering (with this region's records only)
    nlay_side = 0
    layers_mask = np.zeros(n_sel, dtype=bool)
    layer_id = np.zeros(n_sel, dtype=np.int64)
    ref_win = reg_n2 & in_win
    n_ref = int(ref_win.sum())
    if n_ref >= 64:
        n = int(np.floor(np.sqrt(n_ref / 400.0)))
        n = max(2, min(8, n))
        nlay_side = n
        hd_ref = hard[ref_win]
        e = np.quantile(hd_ref, 0.01 + 0.98 * np.arange(n + 1) / n)
        kb = np.searchsorted(e, hard, side="right") - 1
        kb = np.where(hard >= e[-1], -1, kb)
        kb = np.where(hard < e[0], -1, kb)
        kb = np.where(kb >= n, -1, kb)
        kb = np.where(reg_sel, kb, -1)
        for k in range(n):
            kmask = kb == k
            ref_k = kmask & ref_win
            if ref_k.sum() < 4 * n:
                continue
            f = np.quantile(soft[ref_k], 0.01 + 0.98 * np.arange(n + 1) / n)
            lb = np.searchsorted(f, soft, side="right") - 1
            lb = np.where(soft >= f[-1], -1, lb)
            lb = np.where(soft < f[0], -1, lb)
            lb = np.where(lb >= n, -1, lb)
            use = kmask & (lb >= 0)
            layers_mask |= use
            layer_id[use] = k * n + lb[use]

    nlay = nlay_side * nlay_side
    # self-check: layered records must not exceed the region's selected records
    n_layered = int(layers_mask.sum())
    assert n_layered <= int(reg_sel.sum()), "layered records exceed region records"

    # ---- R8: per layer histograms
    T2_l = np.zeros(max(nlay, 1))
    T3_l = np.zeros(max(nlay, 1))
    H2_l = np.zeros((max(nlay, 1), NBIN))
    H3_l = np.zeros((max(nlay, 1), NBIN))
    if nlay > 0:
        lid = layer_id[layers_mask]
        is2 = is_n2[layers_mask]
        is3 = is_n3p1[layers_mask]
        bc = binc[layers_mask]
        H2_l = np.bincount(lid[is2] * NBIN + bc[is2], minlength=nlay * NBIN).reshape(nlay, NBIN).astype(np.float64)
        H3_l = np.bincount(lid[is3] * NBIN + bc[is3], minlength=nlay * NBIN).reshape(nlay, NBIN).astype(np.float64)
        T2_l = r5(H2_l)[2]
        T3_l = r5(H3_l)[2]
    used = (T2_l >= 100) & (T3_l >= 100) if nlay > 0 else np.zeros(0, dtype=bool)
    n_used = int(used.sum())

    if n_used > 0:
        RH = H2_l[used]
        TH = H3_l[used]
        wT2 = T2_l[used]
        wT3 = T3_l[used]
        al = aligned_diffs(RH, TH, wT2, wT3)
        ret_n2 = float(wT2.sum() / T_n2) if T_n2 > 0 else float("nan")
        ret_n3 = float(wT3.sum() / T_n3) if T_n3 > 0 else float("nan")
    else:
        RH = np.zeros((0, NBIN))
        TH = np.zeros((0, NBIN))
        wT2 = np.zeros(0)
        wT3 = np.zeros(0)
        al = (float("nan"), float("nan"))
        ret_n2 = 0.0
        ret_n3 = 0.0

    results[r] = dict(n=nlay_side, nlay=nlay, n_used=n_used, used=used, RH=RH, TH=TH,
                      wT2=wT2, wT3=wT3, T_n2=T_n2, T_n3=T_n3, ret_n2=ret_n2, ret_n3=ret_n3,
                      h2=h2, h3=h3, unal=und, ali=al, n_ref=n_ref, n_layered=n_layered,
                      reg_sel=int(reg_sel.sum()), reg_n2=int(reg_n2.sum()), reg_n3=int(reg_n3.sum()))

print("per-region layer record counts (layered <= selected):")
for r in GOOD_REGIONS:
    d = results[r]
    print("  region " + str(r) + ": selected " + str(d["reg_sel"]) + ", N2 " + str(d["reg_n2"]) + ", N3p1 " + str(d["reg_n3"]) + ", n_ref " + str(d["n_ref"]) + ", layered " + str(d["n_layered"]))
print("")
sys.stdout.flush()

# ---------------------------------------------------------------- whole-sample (R9 basis)
sel_n2 = is_n2
sel_n3 = is_n3p1
H2_all = hist_ref(sel_n2)
H3_all = hist_ref(sel_n3)
W2_all = r5(H2_all[None, :])
W3_all = r5(H3_all[None, :])
T2_all = W2_all[2][0]
T3_all = W3_all[2][0]
und_all = unaligned_diffs(np.stack([H2_all, H3_all]))

# combined aligned: concatenate all regions' layers
RH_c = np.concatenate([results[r]["RH"] for r in GOOD_REGIONS], axis=0)
TH_c = np.concatenate([results[r]["TH"] for r in GOOD_REGIONS], axis=0)
w2_c = np.concatenate([results[r]["wT2"] for r in GOOD_REGIONS])
w3_c = np.concatenate([results[r]["wT3"] for r in GOOD_REGIONS])
if RH_c.shape[0] > 0:
    ali_all = aligned_diffs(RH_c, TH_c, w2_c, w3_c)
    ret_all_n2 = float(w2_c.sum() / T2_all)
    ret_all_n3 = float(w3_c.sum() / T3_all)
else:
    ali_all = (float("nan"), float("nan"))
    ret_all_n2 = float("nan")
    ret_all_n3 = float("nan")
nlay_total_all = sum(results[r]["nlay"] for r in GOOD_REGIONS)
nused_total_all = RH_c.shape[0]

# ---------------------------------------------------------------- R10: Poisson resampling
rng = np.random.default_rng(SEED)


def toy(hist):
    return rng.poisson(hist).astype(np.float64)


def weight_vec(T2c, T3c):
    good = (T3c > 0) & (T2c > 0)
    return np.where(good, T2c / np.where(good, T3c, 1.0), 0.0), good


def sim_aligned(RH, TH, wT2, wT3, weight, good):
    """weight/good fixed from central values; histograms resampled."""
    HL = RH.sum(axis=0)
    WW, _ = weight_vec(wT2, wT3)
    HT = (TH * WW[:, None]).sum(axis=0)
    wa, qa, _ = r5(HL[None, :])
    wb, qb, _ = r5(HT[None, :])
    return (wb[0] / wa[0] - 1.0) * 100.0, qb[0] - qa[0]


errs = {}
n_layers_total_max = max([results[r]["nlay"] for r in GOOD_REGIONS] + [0])
t1 = time.time()
for rr in range(12):
    r = GOOD_REGIONS[rr]
    d = results[r]
    res = np.zeros((NTOY, 4))
    if d["n_used"] > 0:
        WW, good = weight_vec(d["wT2"], d["wT3"])
    for t in range(NTOY):
        a, b = toy(d["h2"]), toy(d["h3"])
        res[t, 0:2] = unaligned_diffs(np.stack([a, b]))
        if d["n_used"] > 0:
            res[t, 2:4] = sim_aligned(toy(d["RH"]), toy(d["TH"]), d["wT2"], d["wT3"], WW, good)
        else:
            res[t, 2:4] = np.nan
    errs[r] = res.std(axis=0, ddof=1)
print("toy per-region done, elapsed " + str(round(time.time() - t1, 1)) + " s")
sys.stdout.flush()

res_all = np.zeros((NTOY, 4))
WW_c, good_c = weight_vec(w2_c, w3_c) if RH_c.shape[0] > 0 else (np.zeros(0), np.zeros(0, dtype=bool))
for t in range(NTOY):
    a, b = toy(H2_all), toy(H3_all)
    res_all[t, 0:2] = unaligned_diffs(np.stack([a, b]))
    if RH_c.shape[0] > 0:
        res_all[t, 2:4] = sim_aligned(toy(RH_c), toy(TH_c), w2_c, w3_c, WW_c, good_c)
    else:
        res_all[t, 2:4] = np.nan
errs["all"] = res_all.std(axis=0, ddof=1)
print("toy all done, elapsed " + str(round(time.time() - t0, 1)) + " s")
print("")

# ---------------------------------------------------------------- print (ii)
SZ_W = 1.1
SZ_P = 0.000216783


def report_row(name, n, T2, T3, un, e_un, al, e_al, nlay, nused, ret2, ret3):
    vw_u = verdict(un[0], e_un[0], SZ_W)
    vp_u = verdict(un[1], e_un[1], SZ_P)
    if np.all(np.isnan(al)):
        vw_a = vp_a = "n/a"
    else:
        vw_a = verdict(al[0], e_al[0], SZ_W)
        vp_a = verdict(al[1], e_al[1], SZ_P)
    print(name + " | n=" + str(n) + " | T_N2=" + fmt(T2) + " | T_N3p1=" + fmt(T3)
          + " | unaligned dW=(" + fmt(un[0]) + " +- " + fmt(e_un[0]) + ") %"
          + " | unaligned dpos=(" + fmt(un[1]) + " +- " + fmt(e_un[1]) + ")"
          + " | aligned dW=(" + fmt(al[0]) + " +- " + fmt(e_al[0]) + ") %"
          + " | aligned dpos=(" + fmt(al[1]) + " +- " + fmt(e_al[1]) + ")"
          + " | verdict unaligned: " + vw_u + " / " + vp_u
          + " | verdict aligned: " + vw_a + " / " + vp_a
          + " | layers " + str(nused) + "/" + str(nlay)
          + " | retained N2 " + fmt(ret2) + " N3p1 " + fmt(ret3))
    return vw_u, vp_u, vw_a, vp_a


voids = {}
for rr in range(12):
    r = GOOD_REGIONS[rr]
    d = results[r]
    e = errs[r]
    voids[r] = report_row("region " + str(r).rjust(2), d["n"], d["T_n2"], d["T_n3"], d["unal"], e[0:2], d["ali"], e[2:4],
                          d["nlay"], d["n_used"], d["ret_n2"], d["ret_n3"])
    print("")
    sys.stdout.flush()

ved = report_row("all 12 ", "-", T2_all, T3_all, und_all, errs["all"][0:2], ali_all, errs["all"][2:4],
                 nlay_total_all, nused_total_all, ret_all_n2, ret_all_n3)
print("")
print("note: layers total for all 12 = " + str(nlay_total_all) + " (768 would be if every region had n=8)")
print("")

# ---------------------------------------------------------------- (iii)
print("(iii)")
print("aligned width diff / unaligned width diff, combined: " + fmt(ali_all[0] / und_all[0])
      + "  -> 1 - aligned/unaligned = " + fmt(1.0 - ali_all[0] / und_all[0]))
print("fraction of the unaligned width difference removed by alignment: " + fmt(100.0 * (1.0 - ali_all[0] / und_all[0])) + " %")
print("aligned peak diff / unaligned peak diff, combined: " + fmt(ali_all[1] / und_all[1]))
print("aligned peak diff / 3.0969: " + fmt(ali_all[1] / 3.0969))
print("aligned peak diff / 0.000216783: " + fmt(ali_all[1] / SZ_P))
print("aligned width diff / 1.1: " + fmt(ali_all[0] / SZ_W))
print("abs(aligned peak diff) / 0.000216783: " + fmt(abs(ali_all[1]) / SZ_P))
print("")

# ---------------------------------------------------------------- (iv)
print("(iv)")
neg = [r for r in GOOD_REGIONS if results[r]["ali"][1] < 0]
print("regions with negative aligned peak diff: " + str(len(neg)) + " " + str(neg))
diffp = [r for r in GOOD_REGIONS if voids[r][3] == "different"]
print("regions with peak verdict different: " + str(len(diffp)) + " " + str(diffp))
samep = [r for r in GOOD_REGIONS if voids[r][3] == "same"]
undp = [r for r in GOOD_REGIONS if voids[r][3] == "undetermined"]
print("regions with peak verdict same: " + str(len(samep)) + " " + str(samep))
print("regions with peak verdict undetermined: " + str(len(undp)) + " " + str(undp))
for name, vi in (("width", 2), ("peak", 3)):
    d = [r for r in GOOD_REGIONS if voids[r][vi] == "different"]
    s = [r for r in GOOD_REGIONS if voids[r][vi] == "same"]
    u = [r for r in GOOD_REGIONS if voids[r][vi] == "undetermined"]
    print("aligned " + name + " verdict: different " + str(len(d)) + " " + str(d) + "; same " + str(len(s)) + " " + str(s) + "; undetermined " + str(len(u)) + " " + str(u))
print("")

# ---------------------------------------------------------------- (v)
print("(v)")
other_sel = ~is_n2
T_other_all = r5(hist_ref(other_sel)[None, :])[2][0]
print("T_N2 all = " + fmt(T2_all) + ", T_other all = " + fmt(T_other_all) + ", fraction = " + fmt(T2_all / (T2_all + T_other_all)))
for r in [1, 6, 11, 16]:
    reg_sel = region == r
    t2 = results[r]["T_n2"]
    to = r5(hist_ref(reg_sel & other_sel)[None, :])[2][0]
    print("region " + str(r) + ": T_N2 = " + fmt(t2) + ", T_other = " + fmt(to) + ", fraction = " + fmt(t2 / (t2 + to)))
print("")
print("seed used for the 200 resamples: " + str(SEED) + "; count " + str(NTOY) + "; std with ddof=1")
print("total elapsed " + str(round(time.time() - t0, 1)) + " s")
