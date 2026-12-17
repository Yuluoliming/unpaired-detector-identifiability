"""Diagnose the spectrum fit on synthetic groups with controllable xg scatter."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

def build(spread, seed=5, ny=I.N_Y):
    rng = np.random.default_rng(seed)
    ipre, iy, ilo, ihi, ipt = np.meshgrid(
        np.arange(4), np.arange(ny), np.arange(7, I.N_LO), np.arange(8, I.N_HI),
        np.arange(I.N_PT), indexing="ij")
    ipre = ipre.ravel(); iy = iy.ravel(); ilo = ilo.ravel(); ihi = ihi.ravel(); ipt = ipt.ravel()
    B = rng.uniform(20.0, 40.0, size=iy.size)
    xk = np.log(np.sqrt(I.PT[ipt] * I.PT[ipt + 1]) / 30.0)
    xg = xk + rng.normal(0.0, spread, size=iy.size)
    par_true = np.array([[2.0 + 0.1 * j, 3.0 + 0.2 * j, 0.6 + 0.05 * j] for j in range(ny)])
    e1_true = np.ones(I.N_LO); e2_true = np.ones(I.N_HI)
    for i in range(I.N_LO):
        if I.E_LO[i + 1] <= 14 and i >= 7:
            e1_true[i] = 1.0 + 0.05 * (i - 7)
    for i in range(I.N_HI):
        if I.E_HI[i + 1] <= 20 and i >= 8:
            e2_true[i] = 1.0 - 0.03 * (i - 8)
    sg = par_true[iy]
    Wt = B * np.exp(I.curve_L(xg, sg[:, 0], sg[:, 1], sg[:, 2])) * e1_true[ilo] * e2_true[ihi]
    d_lo_t = np.bincount(ilo, weights=Wt, minlength=I.N_LO)
    d_hi_t = np.bincount(ihi, weights=Wt, minlength=I.N_HI)
    flat = iy * I.N_PT + ipt
    d_pt_t = np.bincount(flat, weights=Wt, minlength=ny * I.N_PT).reshape(ny, I.N_PT)
    return dict(B=B, xg=xg, iy=iy, ilo=ilo, ihi=ihi, ipt=ipt, xk=xk,
                par_true=par_true, e1_true=e1_true, e2_true=e2_true,
                d_lo_t=d_lo_t, d_hi_t=d_hi_t, d_pt_t=d_pt_t)

for spread in (0.0, 0.05, 0.1, 0.2, 0.4):
    g = build(spread)
    rng = np.random.default_rng(7)
    d_lo = rng.poisson(g["d_lo_t"]).astype(float)
    d_hi = rng.poisson(g["d_hi_t"]).astype(float)
    d_pt = rng.poisson(g["d_pt_t"]).astype(float)
    fits = []
    for maxit in (1, 2, 5, 20, 100):
        f = I.fit_spectrum(g["B"], g["xg"], g["iy"], g["ilo"], g["ihi"], g["ipt"],
                           d_lo, d_hi, d_pt, d_pt.copy(), maxiter=maxit, tol=0.0)
        fits.append((maxit, f["passes"], float(np.max(np.abs(f["par"] - g["par_true"]))),
                     float(np.max(np.abs(f["e1"][7:14] / g["e1_true"][7:14] - 1))),
                     float(np.max(np.abs(f["e2"][8:14] / g["e2_true"][8:14] - 1))),
                     f["change"]))
    print("spread", spread)
    for row in fits:
        print("   maxit %4d passes %4d  dpar %.4g  de1 %.3g  de2 %.3g  change %.3g" % row)
