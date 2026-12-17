import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
DATA = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
NPARTS = 19

# ---------- constants ----------
NBIN = 1900
BIN = 0.0005
X0 = 2.60
REGIONS = [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]
ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
LEFT_BIN = (200, 599)
RIGHT_BIN = (1400, 1799)
SIG_BIN = (700, 1299)
SIG_LO = 2.95
LEFT_X = 2.80
RIGHT_X = 3.40
NDRAW = 200
SEED = 20261120
Z_HALFWIDTH = 2.968
EFFECT_W = 1.1
EFFECT_P = 0.000216783
JPSI = 3.0969
NLAYER_TOTAL = 768


def bin_center(idx):
    return X0 + BIN * (np.asarray(idx, dtype=np.float64) + 0.5)


def peak(h):
    """R5 unweighted: h is length-1900 histogram. Returns dict with W, pos, T."""
    h = np.asarray(h, dtype=np.float64)
    left = h[LEFT_BIN[0]:LEFT_BIN[1] + 1]
    right = h[RIGHT_BIN[0]:RIGHT_BIN[1] + 1]
    n_left = LEFT_BIN[1] - LEFT_BIN[0] + 1
    n_right = RIGHT_BIN[1] - RIGHT_BIN[0] + 1
    a_mean = left.sum() / n_left
    b_mean = right.sum() / n_right
    # straight line through (2.80, a_mean) and (3.40, b_mean); background at every bin center
    idx = np.arange(NBIN, dtype=np.float64)
    centers = bin_center(idx)
    slope = (b_mean - a_mean) / (RIGHT_X - LEFT_X)
    bkg = a_mean + slope * (centers - LEFT_X)
    s = h[SIG_BIN[0]:SIG_BIN[1] + 1] - bkg[SIG_BIN[0]:SIG_BIN[1] + 1]
    T = s.sum()
    if T <= 0:
        return {"T": float(T), "W": float("nan"), "pos": float("nan")}

    def q(p):
        t = p * T
        c = np.cumsum(s)
        idxs = np.nonzero(c >= t)[0]
        k = int(idxs[0]) if len(idxs) else 599
        cprev = c[k - 1] if k > 0 else 0.0
        f = (t - cprev) / s[k] if s[k] > 0 else 0.0
        return SIG_LO + BIN * (k + f)

    q16 = q(0.16)
    q50 = q(0.5)
    q84 = q(0.84)
    return {"T": float(T), "W": (q84 - q16) / 2.0, "pos": q50, "q16": q16, "q50": q50, "q84": q84}


def peak_pair(hN2, hN3, wNone=None):
    """Returns width diff (%) and pos diff (GeV)."""
    r2 = peak(hN2)
    r3 = peak(hN3)
    return (r3["W"] / r2["W"] - 1.0) * 100.0, r3["pos"] - r2["pos"]


def peak_pair_weighted(ref, test_list):
    """R8: ref = sum of N2 histograms over used layers (plain).
    test = sum over used layers of test_h * w. Then compare."""
    return peak_pair(ref, test_list)


# ---------- pass 1: read, select, accumulate ----------
t0 = time.time()
sel_pt = []      # arrays per file
sel_eta = []
sel_bin = []
sel_nmu = []
sel_evt = []
sel_regional_hist = {r: np.zeros(NBIN, dtype=np.int64) for r in REGIONS}
n_total = 0

for i in range(NPARTS):
    path = os.path.join(DATA, "part-{0:04d}.npz".format(i))
    with np.load(path) as z:
        pt1 = z["pt1"]; eta1 = z["eta1"]; pt2 = z["pt2"]; eta2 = z["eta2"]
        m = z["m"]; nMuon = z["nMuon"]; evt = z["event_id"]
    n_total += len(pt1)
    ok = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
    idx = np.nonzero(ok)[0]
    pt1s = pt1[idx]; pt2s = pt2[idx]
    avg_pt = (pt1s + pt2s) / 2.0
    avg_eta = (np.abs(eta1[idx]) + np.abs(eta2[idx])) / 2.0
    etabin = np.digitize(avg_eta, ETA_EDGES[1:-1])  # 0..3
    ptbin = np.digitize(avg_pt, PT_EDGES[1:-1])     # 0..4
    region = etabin * 5 + ptbin
    ms = m[idx]
    bidx = np.floor((ms - X0) / BIN).astype(np.int64)
    keep = np.isin(region, REGIONS) & (bidx >= 0) & (bidx < NBIN)
    # also must be inside eta/pt band edges exactly
    keep &= (avg_eta >= 0.0) & (avg_eta < 2.4)
    keep &= (avg_pt >= 3.5) & (avg_pt < 200.0)
    fi = idx[keep]
    sel_pt.append((pt1[fi], pt2[fi]))
    sel_eta.append(region[keep])
    sel_bin.append(bidx[keep])
    sel_nmu.append(nMuon[fi].astype(np.int64))
    sel_evt.append(evt[fi])
    print("part {0:04d}: read {1:d}, selected {2:d}, elapsed {3:.1f}s".format(i, len(pt1), int(keep.sum()), time.time() - t0), flush=True)
    del pt1, eta1, pt2, eta2, m, nMuon, evt

pt1a = np.concatenate([a for a, b in sel_pt])
pt2a = np.concatenate([b for a, b in sel_pt])
reg_a = np.concatenate(sel_eta)
bin_a = np.concatenate(sel_bin)
nmu_a = np.concatenate(sel_nmu)
evt_a = np.concatenate(sel_evt)
del sel_pt, sel_eta, sel_bin, sel_nmu, sel_evt

nsel = len(bin_a)
uniq_evt, evt_inv = np.unique(evt_a, return_inverse=True)
mult = np.bincount(evt_inv)[evt_inv]
isN2 = nmu_a == 2
isN3p1 = (nmu_a >= 3) & (mult == 1)

print("", flush=True)
print("===== (i) counts =====", flush=True)
print("total raw records read: {0:d}".format(n_total), flush=True)
print("selected records: {0:d}".format(nsel), flush=True)
print("distinct events among selected: {0:d}".format(len(uniq_evt)), flush=True)
print("N2 records: {0:d}".format(int(isN2.sum())), flush=True)
print("N3p1 records: {0:d}".format(int(isN3p1.sum())), flush=True)
print("other selected records: {0:d}".format(int((~isN2).sum())), flush=True)

# per-region selection masks
reg_mask = {r: (reg_a == r) for r in REGIONS}
ALL = np.ones(nsel, dtype=bool)

# ---------- build histograms ----------
def hists_for(mask):
    """returns (hN2, hN3) for records in mask"""
    m2 = mask & isN2
    m3 = mask & isN3p1
    h2 = np.bincount(bin_a[m2], minlength=NBIN).astype(np.float64)
    h3 = np.bincount(bin_a[m3], minlength=NBIN).astype(np.float64)
    return h2, h3


# ---------- R7 layering ----------
def qlinear(x, q):
    return float(np.quantile(x, q))


def build_layers(mask_region):
    m2 = mask_region & isN2
    n_ref = int((m2 & (bin_a >= SIG_BIN[0]) & (bin_a <= SIG_BIN[1])).sum())
    if n_ref < 64:
        return None
    n = int(np.floor(np.sqrt(n_ref / 400.0)))
    n = max(2, min(8, n))
    hard = np.maximum(pt1a, pt2a)
    soft = np.minimum(pt1a, pt2a)
    mref = m2 & (bin_a >= SIG_BIN[0]) & (bin_a <= SIG_BIN[1])
    ref_hard = hard[mref]
    e = np.array([qlinear(ref_hard, 0.01 + 0.98 * j / n) for j in range(n + 1)])
    layer = np.full(nsel, -1, dtype=np.int64)
    kk = np.digitize(hard, e[1:-1])  # 0..n-1
    in_hard = (hard >= e[0]) & (hard < e[-1])
    # per hard-slice soft edges
    valid_slice = np.zeros(n, dtype=bool)
    edges = []
    for k in range(n):
        sel_k = mref & in_hard & (kk == k)
        cnt_k = int(sel_k.sum())
        if cnt_k < 4 * n:
            edges.append(None)
            continue
        valid_slice[k] = True
        sk = soft[sel_k]
        ee = np.array([qlinear(sk, 0.01 + 0.98 * j / n) for j in range(n + 1)])
        edges.append(ee)
        in_soft = (soft >= ee[0]) & (soft < ee[-1])
        ll = np.digitize(soft, ee[1:-1])
        m = in_hard & (kk == k) & in_soft
        layer[m] = k * n + ll[m]
    return {"n": n, "n_ref": n_ref, "layer": layer, "neff": None, "e": e}


layer_info = {}
for r in REGIONS:
    layer_info[r] = build_layers(reg_mask[r])

# per-region, per-layer histograms for both classes
L_H2 = {r: {} for r in REGIONS}
L_H3 = {r: {} for r in REGIONS}
for r in REGIONS:
    li = layer_info[r]
    if li is None:
        continue
    lay = li["layer"]
    for k in range(li["n"] * li["n"]):
        m_l = lay == k
        if not m_l.any():
            L_H2[r][k] = np.zeros(NBIN)
            L_H3[r][k] = np.zeros(NBIN)
            continue
        h2, h3 = hists_for(m_l)
        L_H2[r][k] = h2
        L_H3[r][k] = h3


def aligned_results(use_layers):
    """use_layers: list of (region, layer, w) with w float or None(= compute).
    Returns xW, xP, nused, keepfracs given hist dict, plus details."""
    ref = np.zeros(NBIN)
    test = np.zeros(NBIN)
    nused = 0
    keep2 = 0.0
    keep3 = 0.0
    for (r, k) in use_layers:
        h2 = L_H2[r][k]
        h3 = L_H3[r][k]
        p2 = peak(h2)
        p3 = peak(h3)
        if p2["T"] >= 100 and p3["T"] >= 100:
            nused += 1
            w = p2["T"] / p3["T"]
            ref += h2
            test += h3 * w
            keep2 += p2["T"]
            keep3 += p2["T"]
    xW, xP = peak_pair(ref, test)
    return xW, xP, nused, keep2, keep3


# all layers candidate list, with T's computed once
LAY = {}  # (r,k) -> (T2, T3, h2, h3)
for r in REGIONS:
    li = layer_info[r]
    if li is None:
        continue
    for k in range(li["n"] * li["n"]):
        p2 = peak(L_H2[r][k])
        p3 = peak(L_H3[r][k])
        LAY[(r, k)] = (p2["T"], p3["T"])

used_layers_by_region = {}
for r in REGIONS:
    li = layer_info[r]
    if li is None:
        used_layers_by_region[r] = []
        continue
    used = [(r, k) for k in range(li["n"] * li["n"]) if LAY[(r, k)][0] >= 100 and LAY[(r, k)][1] >= 100]
    used_layers_by_region[r] = used

used_all = [x for r in REGIONS for x in used_layers_by_region[r]]


def region_aligned(r):
    h2, h3 = hists_for(reg_mask[r])
    p2 = peak(h2)
    p3 = peak(h3)
    tot2 = p2["T"]
    tot3 = p3["T"]
    used = used_layers_by_region[r]
    ref = np.zeros(NBIN)
    test = np.zeros(NBIN)
    k2 = 0.0
    k3 = 0.0
    for (_, k) in used:
        T2, T3 = LAY[(r, k)]
        ref += L_H2[r][k]
        test += L_H3[r][k] * (T2 / T3)
        k2 += T2
        k3 += T3
    xW, xP = peak_pair(ref, test)
    frac2 = k2 / tot2 if tot2 > 0 else float("nan")
    frac3 = k3 / tot3 if tot3 > 0 else float("nan")
    return xW, xP, frac2, frac3, tot2, tot3


tot_region = {}
for r in REGIONS:
    h2, h3 = hists_for(reg_mask[r])
    tot_region[r] = (peak(h2)["T"], peak(h3)["T"], h2, h3)

h2_all, h3_all = hists_for(ALL)
T2_all = peak(h2_all)["T"]
T3_all = peak(h3_all)["T"]

unal_aligned_region = {}
for r in REGIONS:
    xW, xP = peak_pair(tot_region[r][2], tot_region[r][3])
    aW, aP, f2, f3, t2, t3 = region_aligned(r)
    unal_aligned_region[r] = {"xW": xW, "xP": xP, "aW": aW, "aP": aP, "f2": f2, "f3": f3, "T2": t2, "T3": t3}

# unaligned all
xW_all_unal, xP_all_unal = peak_pair(h2_all, h3_all)
# aligned all
ref_all = np.zeros(NBIN)
test_all = np.zeros(NBIN)
ka2 = 0.0
ka3 = 0.0
for (r, k) in used_all:
    T2, T3 = LAY[(r, k)]
    ref_all += L_H2[r][k]
    test_all += L_H3[r][k] * (T2 / T3)
    ka2 += T2
    ka3 += T3
aW_all, aP_all = peak_pair(ref_all, test_all)
fa2 = ka2 / T2_all
fa3 = ka3 / T3_all

# region 1 |eta| bins equalize: count regions with valid layer (n_ref>=64)
n_valid_region = sum(1 for r in REGIONS if layer_info[r] is not None)

# ---------- R10 Poisson resampling ----------
rng = np.random.default_rng(SEED)

# collect all histograms used at central value
h_list = []      # arrays; index map
idx_map = {}


def add_hist(key, h):
    if key not in idx_map:
        idx_map[key] = len(h_list)
        h_list.append(np.asarray(h, dtype=np.float64))
    return idx_map[key]


for r in REGIONS:
    add_hist(("reg", r, "N2"), tot_region[r][2])
    add_hist(("reg", r, "N3p1"), tot_region[r][3])
add_hist(("all", "N2"), h2_all)
add_hist(("all", "N3p1"), h3_all)
for r in REGIONS:
    li = layer_info[r]
    if li is None:
        continue
    for k in range(li["n"] * li["n"]):
        add_hist(("lay", r, k, "N2"), L_H2[r][k])
        add_hist(("lay", r, k, "N3p1"), L_H3[r][k])

H = np.array(h_list)
nh = H.shape[0]

draws_w = {"unal_all": [], "al_all": []}
draws_p = {"unal_all": [], "al_all": []}
draws_w_r = {r: {"unal": [], "al": []} for r in REGIONS}
draws_p_r = {r: {"unal": [], "al": []} for r in REGIONS}


def peak_np(h):
    left = h[:, LEFT_BIN[0]:LEFT_BIN[1] + 1].sum(axis=1) / 400.0
    right = h[:, RIGHT_BIN[0]:RIGHT_BIN[1] + 1].sum(axis=1) / 400.0
    idx = np.arange(NBIN, dtype=np.float64)
    centers = X0 + BIN * (idx + 0.5)
    slope = ((right - left) / (RIGHT_X - LEFT_X))[:, None]
    bkg = left[:, None] + slope * (centers - LEFT_X)[None, :]
    s = h[:, SIG_BIN[0]:SIG_BIN[1] + 1] - bkg[:, SIG_BIN[0]:SIG_BIN[1] + 1]
    T = s.sum(axis=1)
    c = np.cumsum(s, axis=1)
    out = {"T": T}
    qs = []
    for p in (0.16, 0.5, 0.84):
        t = p * T
        ge = c >= t[:, None]
        has = ge.any(axis=1)
        k = np.argmax(ge, axis=1)
        k = np.where(has, k, 599)
        rows = np.arange(s.shape[0])
        cprev = np.where(k > 0, c[rows, np.maximum(k - 1, 0)], 0.0)
        sk = s[rows, k]
        f = np.where(sk > 0, (t - cprev) / np.where(sk > 0, sk, 1.0), 0.0)
        qs.append(SIG_LO + BIN * (k + f))
    out["q16"], out["q50"], out["q84"] = qs
    out["W"] = (qs[2] - qs[0]) / 2.0
    out["pos"] = qs[1]
    return out


def peak_of_draws(hs_sel):
    return peak_np(hs_sel)


def run_draw(noisy):
    """noisy: (nh x NBIN) array of Poisson draws"""
    # region level
    for r in REGIONS:
        i2 = idx_map[("reg", r, "N2")]
        i3 = idx_map[("reg", r, "N3p1")]
        u2 = noisy[i2]
        u3 = noisy[i3]
        p2 = peak_np(u2[None, :])
        p3 = peak_np(u3[None, :])
        draws_w_r[r]["unal"].append(float((p3["W"][0] / p2["W"][0] - 1) * 100))
        draws_p_r[r]["unal"].append(float(p3["pos"][0] - p2["pos"][0]))
        ref = u2.copy()
        test = np.zeros(NBIN)
        for (_, k) in used_layers_by_region[r]:
            j2 = idx_map[("lay", r, k, "N2")]
            j3 = idx_map[("lay", r, k, "N3p1")]
            T2, T3 = LAY[(r, k)]
            test += noisy[j3] * (T2 / T3)
        q2 = peak_np(ref[None, :])
        q3 = peak_np(test[None, :])
        draws_w_r[r]["al"].append(float((q3["W"][0] / q2["W"][0] - 1) * 100))
        draws_p_r[r]["al"].append(float(q3["pos"][0] - q2["pos"][0]))
    # all
    a2 = noisy[idx_map[("all", "N2")]]
    a3 = noisy[idx_map[("all", "N3p1")]]
    p2 = peak_np(a2[None, :])
    p3 = peak_np(a3[None, :])
    draws_w["unal_all"].append(float((p3["W"][0] / p2["W"][0] - 1) * 100))
    draws_p["unal_all"].append(float(p3["pos"][0] - p2["pos"][0]))
    ref = a2.copy()
    test = np.zeros(NBIN)
    for (r, k) in used_all:
        j3 = idx_map[("lay", r, k, "N3p1")]
        T2, T3 = LAY[(r, k)]
        test += noisy[j3] * (T2 / T3)
    q2 = peak_np(ref[None, :])
    q3 = peak_np(test[None, :])
    draws_w["al_all"].append(float((q3["W"][0] / q2["W"][0] - 1) * 100))
    draws_p["al_all"].append(float(q3["pos"][0] - q2["pos"][0]))


t1 = time.time()
for d in range(NDRAW):
    noisy = rng.poisson(np.clip(H, 0.0, None))
    run_draw(noisy)
    if (d + 1) % 20 == 0:
        print("resample {0:d}/{1:d} elapsed {2:.1f}s".format(d + 1, NDRAW, time.time() - t1), flush=True)


def sd(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.std(x, ddof=1, dtype=np.float64))


def verdict(x, s):
    hw = Z_HALFWIDTH * abs(s)
    if abs(x) > hw and abs(x) > EFFECT_W:
        return "different", hw
    return None, hw


def verdict_w(x, s):
    hw = Z_HALFWIDTH * abs(s)
    if abs(x) > hw and abs(x) > EFFECT_W:
        return "different", hw
    if abs(x) + hw < EFFECT_W:
        return "same", hw
    return "undetermined", hw


def verdict_p(x, s):
    hw = Z_HALFWIDTH * abs(s)
    if abs(x) > hw and abs(x) > EFFECT_P:
        return "different", hw
    if abs(x) + hw < EFFECT_P:
        return "same", hw
    return "undetermined", hw


print("", flush=True)
print("===== (ii) per region and total =====", flush=True)
print("seed = {0:d}, NDRAW = {1:d}, Z factor = {2}".format(SEED, NDRAW, Z_HALFWIDTH), flush=True)
print("", flush=True)
hdr = "reg  n  nref  T_N2  T_N3p1 | unW unW_sd | unP unP_sd | alW alW_sd | alP alP_sd | vW vP | ncand nused fN2 fN3p1"
print(hdr, flush=True)

res = {}
for r in REGIONS:
    li = layer_info[r]
    n = li["n"] if li is not None else 0
    nref = li["n_ref"] if li is not None else 0
    d = unal_aligned_region[r]
    sw = sd(draws_w_r[r]["unal"]) * 1e0
    sp = sd(draws_p_r[r]["unal"])
    aw = sd(draws_w_r[r]["al"])
    ap = sd(draws_p_r[r]["al"])
    vw, hwW = verdict_w(d["aW"], aw)
    vp, hwP = verdict_p(d["aP"], ap)
    nused = len(used_layers_by_region[r])
    ncand = n * n
    res[r] = dict(d, vw=vw, vp=vp)
    print("R{0:d}  n={1:d} nref={2:d} T2={3:.2f} T3={4:.2f} | unW={5:.4f}+-{6:.4f} | unP={7:.6e}+-{8:.6e} | alW={9:.4f}+-{10:.4f} | alP={11:.6e}+-{12:.6e} | {13}/{14} | {15:d} {16:d} f2={17:.4f} f3={18:.4f}".format(
        r, n, nref, d["T2"], d["T3"], d["xW"], sw, d["xP"], sp, d["aW"], aw, d["aP"], ap, vw, vp, ncand, nused, d["f2"], d["f3"]), flush=True)

swA = sd(draws_w["unal_all"]); spA = sd(draws_p["unal_all"])
awA = sd(draws_w["al_all"]); apA = sd(draws_p["al_all"])
vW_all, hwW_all = verdict_w(aW_all, awA)
vP_all, hwP_all = verdict_p(aP_all, apA)
nused_all = len(used_all)
print("", flush=True)
print("ALL  T2={0:.2f} T3={1:.2f} | unW={2:.4f}+-{3:.4f} | unP={4:.6e}+-{5:.6e} | alW={6:.4f}+-{7:.4f} | alP={8:.6e}+-{9:.6e} | vW={10} vP={11} | ncand={12:d} nused={13:d} f2={14:.4f} f3={15:.4f}".format(
    T2_all, T3_all, xW_all_unal, swA, xP_all_unal, spA, aW_all, awA, aP_all, apA, vW_all, vP_all, NLAYER_TOTAL, nused_all, fa2, fa3), flush=True)
print("ALL halfwidths: W {0:.4f} P {1:.6e}".format(hwW_all, hwP_all), flush=True)

# ---------- (iii) ----------
print("", flush=True)
print("===== (iii) totals =====", flush=True)
print("width diff removed fraction (1 - aligned/unaligned) = {0:.6f}".format(1.0 - aW_all / xW_all_unal), flush=True)
print("aligned P / unaligned P = {0:.6f}".format(aP_all / xP_all_unal), flush=True)
print("aligned P / 3.0969 = {0:.6e}".format(aP_all / JPSI), flush=True)
print("aligned W / 1.1 = {0:.6f}".format(aW_all / EFFECT_W), flush=True)
print("|aligned P| / 0.000216783 = {0:.6f}".format(abs(aP_all) / EFFECT_P), flush=True)

# ---------- (iv) ----------
print("", flush=True)
print("===== (iv) region tallies =====", flush=True)
neg = [r for r in REGIONS if unal_aligned_region[r]["aP"] < 0]
print("regions with aligned peak pos diff < 0: {0:d} -> {1}".format(len(neg), neg), flush=True)
dif_p = [r for r in REGIONS if res[r]["vp"] == "different"]
same_p = [r for r in REGIONS if res[r]["vp"] == "same"]
und_p = [r for r in REGIONS if res[r]["vp"] == "undetermined"]
dif_w = [r for r in REGIONS if res[r]["vw"] == "different"]
same_w = [r for r in REGIONS if res[r]["vw"] == "same"]
und_w = [r for r in REGIONS if res[r]["vw"] == "undetermined"]
print("peak verdict different: {0:d} -> {1}".format(len(dif_p), dif_p), flush=True)
print("peak verdict same: {0:d} -> {1}".format(len(same_p), same_p), flush=True)
print("peak verdict undetermined: {0:d} -> {1}".format(len(und_p), und_p), flush=True)
print("width verdict different: {0:d} -> {1}".format(len(dif_w), dif_w), flush=True)
print("width verdict same: {0:d} -> {1}".format(len(same_w), same_w), flush=True)
print("width verdict undetermined: {0:d} -> {1}".format(len(und_w), und_w), flush=True)

# ---------- (v) ----------
print("", flush=True)
print("===== (v) N2 signal fraction of selected =====", flush=True)
# N2 signal over all selected: N2 signal / (N2 signal + rest signal), each computed as own histogram
_rest = hists_for(~isN2)
T_rest_all = peak(_rest[0] + _rest[1])["T"]
print("ALL: T_N2={0:.2f} T_rest={1:.2f} fraction={2:.6f}".format(T2_all, T_rest_all, T2_all / (T2_all + T_rest_all)), flush=True)
r4 = [1, 6, 11, 16]
t2s = sum(tot_region[r][0] for r in r4)
h_rest = sum(hists_for(reg_mask[r] & (~isN2))[0] + hists_for(reg_mask[r] & (~isN2))[1] for r in r4)
trest = peak(h_rest)["T"]
print("ptbin1 (1,6,11,16): T_N2={0:.2f} T_rest={1:.2f} fraction={2:.6f}".format(t2s, trest, t2s / (t2s + trest)), flush=True)

print("", flush=True)
print("===== extra diagnostics =====", flush=True)
print("regions with n_ref < 64 (not layered): {0}".format([r for r in REGIONS if layer_info[r] is None]), flush=True)
for r in REGIONS:
    print("R{0:d}: n={1} e_hard_first={2:.4f} e_hard_last={3:.4f} nused={4}".format(
        r, layer_info[r]["n"] if layer_info[r] else 0,
        layer_info[r]["e"][0] if layer_info[r] else float("nan"),
        layer_info[r]["e"][-1] if layer_info[r] else float("nan"),
        len(used_layers_by_region[r])), flush=True)
print("done, total elapsed {0:.1f}s".format(time.time() - t0), flush=True)
