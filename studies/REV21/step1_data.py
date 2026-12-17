"""Step 1: the data side.  v, dphi_s, the data histograms, the factors a_low/a_high."""
import sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

KIT = r"D:\otus_program_data\weights_background_review_kit"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()

d = np.load(KIT + r"\j5\data_rows.npz")
cell = d["cell"].astype(np.int64)
region = d["region"].astype(np.int64)
mass = d["mass"].astype(np.float64)
mu_lo = d["mu_lo"].astype(np.float64)
mu_hi = d["mu_hi"].astype(np.float64)
pt = d["pt"].astype(np.float64)
absy = d["absy"].astype(np.float64)
dphi = d["dphi"].astype(np.float64)
aeh = d["abs_eta_hi"].astype(np.float64)
n = mass.size
print("data pairs", n)

with open(KIT + r"\j5\background_per_cell.json") as f:
    bg = json.load(f)
cells = [int(c) for c in bg["cells"]]
Bv = np.array([float(x) for x in bg["B"]])
print("cells", cells, "B", Bv.tolist())

above = (mu_lo >= 8.0) & (mu_hi >= 13.0)
print("above the steps", int(above.sum()))

a_low = np.full(len(cells), np.nan)
a_high = np.full(len(cells), np.nan)
n_low = np.zeros(len(cells), dtype=np.int64)
n_high = np.zeros(len(cells), dtype=np.int64)
for k, c in enumerate(cells):
    sel = cell == c
    n_low[k] = int(np.sum(sel & above & (region == -1)))
    n_high[k] = int(np.sum(sel & above & (region == +1)))
    a_low[k] = 0.5 * Bv[k] / n_low[k]
    a_high[k] = 0.5 * Bv[k] / n_high[k]
    print("cell %2d  B %.10g  n_low %d  n_high %d  a_low %.10g  a_high %.10g"
          % (c, Bv[k], n_low[k], n_high[k], a_low[k], a_high[k]))

v = np.zeros(n)
v[region == 0] = 1.0
for k, c in enumerate(cells):
    v[(cell == c) & (region == -1)] = -a_low[k]
    v[(cell == c) & (region == +1)] = -a_high[k]
print("sum v over all pairs", float(v.sum()))
print("sum v over above-step pairs", float(v[above].sum()))
print("variance over above-step pairs", float(np.sum(v[above] ** 2)))

# ---------------------------------------------------------------- dphi_s
ss = np.load(KIT + r"\j5\same_sign_window.npz")
ss_cell = ss["cell"].astype(np.int64)
ss_mass = ss["mass"].astype(np.float64)
dphi_s = dphi.copy()
for k, c in enumerate(cells):
    p = np.sort(ss_mass[ss_cell == c])
    N = p.size
    qp = (np.arange(N) + 0.5) / N
    for r in (-1, +1):
        sel = np.nonzero((cell == c) & (region == r))[0]
        if sel.size == 0:
            print("WARNING no pairs in cell %d region %d" % (c, r))
            continue
        t = I.target_masses(mass[sel], p)
        dphi_s[sel] = dphi[sel] * t / mass[sel]
sb = (region == -1) | (region == +1)
print("sideband mean dphi   (all pairs) %.8f  (above steps) %.8f"
      % (float(dphi[sb].mean()), float(dphi[sb & above].mean())))
print("sideband mean dphi_s (all pairs) %.8f  (above steps) %.8f"
      % (float(dphi_s[sb].mean()), float(dphi_s[sb & above].mean())))

# ---------------------------------------------------------------- bins of the data
ilo = I.bin_of(mu_lo, I.E_LO, I.N_LO)
ihi = I.bin_of(mu_hi, I.E_HI, I.N_HI)
iy = I.bin_of(absy, I.Y, I.N_Y)
ipt = I.bin_of(pt, I.PT)
iyt = I.bin_of(absy, I.YT, I.N_YT)
idp = I.bin_of(dphi_s, I.DP, I.N_DP)
ieh = I.bin_of(aeh, I.EH, I.N_EH)
haspt = (ipt >= 0) & (ipt < I.N_PT)
print("data pairs with a PT bin", int(haspt.sum()), " without (below 10 or >= 64):", int((~haspt).sum()))
print("ipt range", int(ipt.min()), int(ipt.max()))

t1 = I.t1_index(ilo, ihi, iyt)
t2 = I.t2_index(idp, ieh)

# 5.3 histograms: pairs with mu_lo >= 8.5 and mu_hi >= 13.5, both sidebands and window
sel53 = (mu_lo >= 8.5) & (mu_hi >= 13.5)
print("pairs used for 5.3 (mu_lo>=8.5 & mu_hi>=13.5):", int(sel53.sum()))
d_lo = np.bincount(ilo[sel53], weights=v[sel53], minlength=I.N_LO)
d_hi = np.bincount(ihi[sel53], weights=v[sel53], minlength=I.N_HI)
d_pt = np.bincount(iy[sel53 & haspt] * I.N_PT + ipt[sel53 & haspt],
                   weights=v[sel53 & haspt], minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT)
v_pt = np.bincount(iy[sel53 & haspt] * I.N_PT + ipt[sel53 & haspt],
                   weights=v[sel53 & haspt] ** 2, minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT)
print("d_lo", np.array2string(d_lo, precision=4))
print("d_hi", np.array2string(d_hi, precision=4))
print("d_pt per |y| row:", [int(np.sum(d_pt[j] > 300)) for j in range(I.N_Y)], "valid bins per |y| bin")
print("d_pt min/max", float(d_pt.min()), float(d_pt.max()))
print("v_pt min", float(v_pt.min()))

# 7: the data sums g1, g2 over the above-step pairs
g1 = np.bincount(t1[above], weights=v[above], minlength=I.N_LO * I.N_HI * I.N_YT)
g1 = np.maximum(g1, 0.0)
g2 = np.bincount(t2[above], weights=v[above], minlength=I.N_DP * I.N_EH)
print("g1 bins > 0:", int(np.sum(g1 > 0)), " g1 sum", float(g1.sum()))
print("g2 bins >= 100:", int(np.sum(g2 >= 100)), " g2 sum", float(g2.sum()), " g2 min", float(g2.min()))

np.savez(OUT + r"\data_side.npz",
         v=v, dphi_s=dphi_s, above=above, cell=cell, region=region,
         mass=mass, mu_lo=mu_lo, mu_hi=mu_hi, pt=pt, absy=absy, abs_eta_hi=aeh,
         ilo=ilo, ihi=ihi, iy=iy, ipt=ipt, iyt=iyt, idp=idp, ieh=ieh,
         t1=t1, t2=t2,
         d_lo=d_lo, d_hi=d_hi, d_pt=d_pt, v_pt=v_pt, g1=g1, g2=g2,
         a_low=a_low, a_high=a_high, cells=np.array(cells), B=Bv,
         n_low=n_low, n_high=n_high)
print("elapsed %.1f s" % (time.time() - t0))
