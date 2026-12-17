"""Step 2: the model rows.  Groups of section 5.2 and the per-row arrays needed later."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

KIT = r"D:\otus_program_data\weights_background_review_kit"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()

m = np.load(KIT + r"\j\model_rows.npz")
mass = m["mass"]; pt_pre = m["pt_pre"]; absy_pre = m["absy_pre"]
mu_lo = m["mu_lo"]; mu_hi = m["mu_hi"]; pt = m["pt"]
absy = m["absy"]; dphi = m["dphi"]; aeh = m["abs_eta_hi"]
N = mass.size
print("rows", N)

chunk = 4_000_000
K = 120 * I.N_Y * I.N_LO * I.N_HI * (I.N_PT + 1)
print("packed key space", K)
Bsum = np.zeros(K)
BXsum = np.zeros(K)
cnt_all = np.zeros(K, dtype=np.int64)
n_inwin = n_above = n_inwin_above = 0
n_kept_rows = 0
n_row_with_pt = 0

pt_pre_all = np.empty(N, dtype=np.float32)
absy_pre_all = np.empty(N, dtype=np.float32)
above_all = np.zeros(N, dtype=bool)
inwin_all = np.zeros(N, dtype=bool)
t1_all = np.zeros(N, dtype=np.int32)
t2_all = np.zeros(N, dtype=np.int32)

for a in range(0, N, chunk):
    b = min(a + chunk, N)
    ms = mass[a:b]; pp = pt_pre[a:b]; ap = absy_pre[a:b]
    lo = mu_lo[a:b]; hi = mu_hi[a:b]; p = pt[a:b]
    y = absy[a:b]; dp = dphi[a:b]; eh = aeh[a:b]
    inwin = (ms >= 2.95) & (ms < 3.25)
    above = (lo >= 8.0) & (hi >= 13.0)
    n_inwin += int(inwin.sum()); n_above += int(above.sum())
    n_inwin_above += int((inwin & above).sum())

    B = (pp.astype(np.float64) / 30.0) ** 4
    x = np.log(pp.astype(np.float64) / 30.0)
    ilo = I.bin_of(lo, I.E_LO, I.N_LO)
    ihi = I.bin_of(hi, I.E_HI, I.N_HI)
    iy = I.bin_of(ap, I.Y, I.N_Y)
    ipre = I.bin_of(pp, I.PRE, I.PRE.size - 1)
    ipt_r = I.bin_of(p, I.PT)
    ipt = np.where((ipt_r >= 0) & (ipt_r < I.N_PT), ipt_r, -1)
    iyt = I.bin_of(y, I.YT, I.N_YT)
    idp = I.bin_of(dp, I.DP, I.N_DP)
    ieh = I.bin_of(eh, I.EH, I.N_EH)

    pt_pre_all[a:b] = pp
    absy_pre_all[a:b] = ap
    above_all[a:b] = above
    inwin_all[a:b] = inwin
    t1_all[a:b] = I.t1_index(ilo, ihi, iyt)
    t2_all[a:b] = I.t2_index(idp, ieh)

    key_all = ((((ipre * I.N_Y + iy) * I.N_LO + ilo) * I.N_HI + ihi) * (I.N_PT + 1)
               + (ipt + 1))
    cnt_all += np.bincount(key_all[inwin], minlength=K)

    keep = inwin & (ilo >= 7) & (ihi >= 8)
    if np.any(keep):
        kk = key_all[keep]
        Bsum += np.bincount(kk, weights=B[keep], minlength=K)
        BXsum += np.bincount(kk, weights=B[keep] * x[keep], minlength=K)
        n_kept_rows += int(keep.sum())
    n_row_with_pt += int((ipt >= 0).sum())
    print("  chunk %d: %.1f s" % (b, time.time() - t0))

print("rows in the window", n_inwin)
print("rows above the steps", n_above)
print("rows in the window and above the steps", n_inwin_above)
print("rows in kept groups", n_kept_rows)
nz_all = np.nonzero(cnt_all)[0]
nz = np.nonzero(Bsum)[0]
print("groups over the rows in the window (all)", nz_all.size)
print("groups kept (softer bin edge >= 8.5, harder bin edge >= 13.5)", nz.size)


def decode(k):
    ipt = (k % (I.N_PT + 1)) - 1
    k = k // (I.N_PT + 1)
    ihi = k % I.N_HI
    k = k // I.N_HI
    ilo = k % I.N_LO
    k = k // I.N_LO
    iy = k % I.N_Y
    k = k // I.N_Y
    return k, iy, ilo, ihi, ipt


ipre, iy, ilo, ihi, ipt = decode(nz)
B = Bsum[nz]
xg = BXsum[nz] / B
print("kept groups with a PT bin", int(np.sum(ipt >= 0)), "overflow (no PT bin)", int(np.sum(ipt < 0)))
for j in range(I.N_Y):
    print("  |y| bin %d: %d groups" % (j, int(np.sum(iy == j))))
# how far xg sits from the pT-bin centre used by the derivative row
xk = np.log(np.sqrt(I.PT[np.clip(ipt, 0, I.N_PT - 1)] * I.PT[np.clip(ipt, 0, I.N_PT - 1) + 1]) / 30.0)
has = ipt >= 0
for j in range(I.N_Y):
    s = has & (iy == j)
    if np.any(s):
        d = xg[s] - xk[s]
        w = B[s]
        print("  |y| %d: xg-xk mean %.4f  sd %.4f  (B-weighted sd %.4f)"
              % (j, float(d.mean()), float(d.std()), float(np.sqrt(np.average((d - np.average(d, weights=w)) ** 2, weights=w)))))

np.save(OUT + r"\row_pt_pre.npy", pt_pre_all)
np.save(OUT + r"\row_absy_pre.npy", absy_pre_all)
np.save(OUT + r"\row_above.npy", above_all)
np.save(OUT + r"\row_inwin.npy", inwin_all)
np.save(OUT + r"\row_t1.npy", t1_all)
np.save(OUT + r"\row_t2.npy", t2_all)
np.savez(OUT + r"\groups.npz", B=B, xg=xg, ipre=ipre, iy=iy, ilo=ilo, ihi=ihi, ipt=ipt)
with open(OUT + r"\step2_counts.txt", "w", encoding="utf-8") as f:
    f.write("rows %d\ninwin %d\nabove %d\ninwin_above %d\nkept_rows %d\n"
            "groups_all %d\ngroups_kept %d\n"
            % (N, n_inwin, n_above, n_inwin_above, n_kept_rows, nz_all.size, nz.size))
print("elapsed %.1f s" % (time.time() - t0))
