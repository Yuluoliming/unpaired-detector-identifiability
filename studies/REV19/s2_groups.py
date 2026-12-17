"""REV19 step A: form the groups of section 5.2 and the data histograms of 5.3."""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import (KIT, OUT, E_LO, E_HI, E_PT, E_PRE, E_Y, E_YT, E_DP, E_EH,
                          NB_LO, NB_HI, NB_PT, NB_PRE, NB_Y, NB_YT, NB_DP, NB_EH,
                          XL, NpzReader, bin_idx, bin_clip)

t0 = time.time()
r = NpzReader(KIT + r"\model_rows.npz")
N = r.n("mass")
print("model rows:", N)

CHUNK = 4_000_000
NKEY = NB_PRE * NB_Y * NB_LO * NB_HI * (NB_PT + 1)
print("possible group keys:", NKEY)
Bacc = np.zeros(NKEY)
BXacc = np.zeros(NKEY)
n_inwin = 0
n_above = 0
n_above_inwin = 0

for s in range(0, N, CHUNK):
    e = min(s + CHUNK, N)
    mass = r.read64("mass", s, e)
    pt_pre = r.read64("pt_pre", s, e)
    absy_pre = r.read64("absy_pre", s, e)
    mu_lo = r.read64("mu_lo", s, e)
    mu_hi = r.read64("mu_hi", s, e)
    pt = r.read64("pt", s, e)
    abv = (mu_lo >= 8.0) & (mu_hi >= 13.0)
    n_above += int(abv.sum())
    inwin = (mass >= 2.95) & (mass < 3.25)
    n_inwin += int(inwin.sum())
    n_above_inwin += int((abv & inwin).sum())
    sel = inwin
    if not sel.any():
        continue
    b = (pt_pre[sel] / 30.0) ** 4
    x = np.log(pt_pre[sel] / 30.0)
    ilo = bin_clip(mu_lo[sel], E_LO, NB_LO)
    ihi = bin_clip(mu_hi[sel], E_HI, NB_HI)
    ipre = bin_clip(pt_pre[sel], E_PRE, NB_PRE)
    iy = bin_clip(absy_pre[sel], E_Y, NB_Y)
    ipt = bin_idx(pt[sel], E_PT)
    ipt = np.where((ipt < 0) | (ipt >= NB_PT), NB_PT, ipt)   # one sentinel: "no PT bin"
    key = ((((ipre * NB_Y + iy) * NB_LO + ilo) * NB_HI + ihi) * (NB_PT + 1) + ipt)
    Bacc += np.bincount(key, weights=b, minlength=NKEY)
    BXacc += np.bincount(key, weights=b * x, minlength=NKEY)
    print("  rows %9d-%9d  in window %9d  keys filled %d  %.1f s"
          % (s, e, int(sel.sum()), int((Bacc > 0).sum()), time.time() - t0))

nz = np.nonzero(Bacc > 0)[0]
print("groups formed (all):", nz.size)
ipt_u = nz % (NB_PT + 1)
t = nz // (NB_PT + 1)
ihi_u = t % NB_HI
t = t // NB_HI
ilo_u = t % NB_LO
t = t // NB_LO
iy_u = t % NB_Y
ipre_u = t // NB_Y
keep = (ilo_u >= 7) & (ihi_u >= 8)     # softer-muon lower edge >= 8.5, harder >= 13.5
print("groups kept:", int(keep.sum()), " dropped:", int((~keep).sum()))
B = Bacc[nz[keep]]
xg = BXacc[nz[keep]] / B
ik = nz[keep]
ipt_k = ik % (NB_PT + 1)
t = ik // (NB_PT + 1)
ihi_k = t % NB_HI
t = t // NB_HI
ilo_k = t % NB_LO
t = t // NB_LO
iy_k = t % NB_Y
ipre_k = t // NB_Y
np.savez(os.path.join(OUT, "groups.npz"),
         B=B, xg=xg, iy=iy_k.astype(np.int16), ilo=ilo_k.astype(np.int16),
         ihi=ihi_k.astype(np.int16), ipt=ipt_k.astype(np.int16),
         ipre=ipre_k.astype(np.int16),
         n_model=N, n_inwin=n_inwin, n_above=n_above, n_above_inwin=n_above_inwin,
         n_groups_all=nz.size, n_groups_kept=int(keep.sum()))
print("groups.npz written; %d groups kept; mean B %.6g" % (B.size, B.mean()))

# ---------------------------------------------------------------- the data (5.3 / 7)
d = NpzReader(KIT + r"\data_rows.npz")
nd = d.n("cell")
cc = json.load(open(KIT + r"\c_per_cell.json"))
cells = np.array(cc["cells"], dtype=np.int64)
cvals = np.array([float(x) for x in cc["c"]], dtype=float)
dmu_lo = d.read64("mu_lo")
dmu_hi = d.read64("mu_hi")
dpt = d.read64("pt")
dabsy = d.read64("absy")
dphi = d.read64("dphi")
deta = d.read64("abs_eta_hi")
cell = d.read("cell").astype(np.int64)
region = d.read("region").astype(np.int64)
v = np.empty(nd)
v[region == 1] = 1.0
mneg = region == -1
v[mneg] = -0.75
for cc_, cv in zip(cells, cvals):
    v[mneg & (cell == cc_)] = -cv
print("data pairs %d ; sum of v (all) %.6f ; sum of v^2 (all) %.6f"
      % (nd, float(v.sum()), float((v * v).sum())))

m85 = (dmu_lo >= 8.5) & (dmu_hi >= 13.5)
msq = (dmu_lo >= 8.0) & (dmu_hi >= 13.0)
print("data pairs with mu_lo>=8.5 & mu_hi>=13.5: %d  (sum of v %.6f, variance %.6f)"
      % (int(m85.sum()), float(v[m85].sum()), float((v[m85] ** 2).sum())))
print("data pairs above the steps (8,13):        %d  (sum of v %.6f)"
      % (int(msq.sum()), float(v[msq].sum())))

dlo_idx = bin_clip(dmu_lo, E_LO, NB_LO)
dhi_idx = bin_clip(dmu_hi, E_HI, NB_HI)
dy_idx = bin_clip(dabsy, E_Y, NB_Y)
dpt_idx = bin_idx(dpt, E_PT)
dpt_ok = (dpt_idx >= 0) & (dpt_idx < NB_PT)

d_lo = np.bincount(dlo_idx[m85], weights=v[m85], minlength=NB_LO)
d_hi = np.bincount(dhi_idx[m85], weights=v[m85], minlength=NB_HI)
flat = dy_idx * NB_PT + np.where(dpt_ok, dpt_idx, 0)
sel = m85 & dpt_ok
d_pt = np.bincount(flat[sel], weights=v[sel], minlength=NB_Y * NB_PT).reshape(NB_Y, NB_PT)
v_pt = np.bincount(flat[sel], weights=v[sel] ** 2, minlength=NB_Y * NB_PT).reshape(NB_Y, NB_PT)
print("valid (|y|,pT) bins with d_pt > 300: %d of %d"
      % (int((d_pt > 300).sum()), NB_Y * NB_PT))
print("per |y| bin valid counts:", [int((d_pt[j] > 300).sum()) for j in range(NB_Y)])

# section 7: the data above the steps
t1lo = bin_clip(dmu_lo, E_LO, NB_LO)
t1hi = bin_clip(dmu_hi, E_HI, NB_HI)
t1y = bin_clip(dabsy, E_YT, NB_YT)
t2dp = bin_clip(dphi, E_DP, NB_DP)
t2eh = bin_clip(deta, E_EH, NB_EH)
T1idx_d = (t1lo * NB_HI + t1hi) * NB_YT + t1y
T2idx_d = t2dp * NB_EH + t2eh
g1 = np.bincount(T1idx_d[msq], weights=v[msq], minlength=NB_LO * NB_HI * NB_YT)
g2 = np.bincount(T2idx_d[msq], weights=v[msq], minlength=NB_DP * NB_EH)
g1 = np.maximum(g1, 0.0)
print("g1 filled bins %d ; g2 filled bins %d ; g2 >= 100: %d"
      % (int((g1 > 0).sum()), int((g2 > 0).sum()), int((g2 >= 100).sum())))

np.savez(os.path.join(OUT, "data_hist.npz"),
         d_lo=d_lo, d_hi=d_hi, d_pt=d_pt, v_pt=v_pt, g1=g1, g2=g2,
         n_data=nd, sum_v=float(v.sum()), sum_v2=float((v * v).sum()),
         n_d85=int(m85.sum()), sum_v85=float(v[m85].sum()),
         n_dsq=int(msq.sum()), sum_vsq=float(v[msq].sum()),
         dpt_ok=int(sel.sum()))
print("data_hist.npz written")
print("step A total %.1f s" % (time.time() - t0))
