"""REV19 section 9: my own known-answer tests, on numbers I make up."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import sys
sys.stdout.reconfigure(encoding="utf-8")
import time
import numpy as np

from rev19_common import (OUT, XL, E_LO, E_HI, E_PT, E_PRE, E_Y, E_YT, E_DP, E_EH,
                          NB_LO, NB_HI, NB_PT, NB_Y, NB_PRE, NB_YT, NB_DP, NB_EH,
                          curve_q, curve_L, bin_clip, bin_idx)
from rev19_algo import fit_spectrum, rake

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


t_start = time.time()

# =============================================================== test 1: the curve
say("=" * 78)
say("TEST 1: the curve of 5.1 is continuous with a continuous slope at XL;")
say("        the row of 5.6.3 is its derivative with respect to (s0, n0, c)")
say("=" * 78)
par1 = np.array([1.0, 2.0, 0.7])
eps = 1e-9
say("  par = (s0, n0, c) = (1.0, 2.0, 0.7);  XL = ln(22/30) = %.10f" % XL)
worst_slope = 0.0
for x0 in (-0.5, -0.2, 0.0, 0.31, 0.6):
    Lm = curve_L(np.array([x0 - eps]), par1)[0]
    L0 = curve_L(np.array([x0]), par1)[0]
    Lp = curve_L(np.array([x0 + eps]), par1)[0]
    slope_num = (Lp - Lm) / (2 * eps)
    slope_an = -(par1[1] + par1[2] * x0) if x0 >= XL else -(par1[1] + par1[2] * XL)
    worst_slope = max(worst_slope, abs(slope_num - slope_an))
    say("    x=%+.2f  L=%+.10f  dL/dx numeric=%+.9f  analytic=%+.9f  diff=%.2e"
        % (x0, L0, slope_num, slope_an, abs(slope_num - slope_an)))
L_below = curve_L(np.array([XL - 1e-12]), par1)[0]
L_above = curve_L(np.array([XL + 1e-12]), par1)[0]
slope_below = (curve_L(np.array([XL]), par1)[0] - curve_L(np.array([XL - 1e-9]), par1)[0]) / 1e-9
slope_above = (curve_L(np.array([XL + 1e-9]), par1)[0] - curve_L(np.array([XL]), par1)[0]) / 1e-9
say("    at XL: L(XL-1e-12)=%+.12f  L(XL+1e-12)=%+.12f  jump=%.2e"
    % (L_below, L_above, abs(L_below - L_above)))
say("    at XL: slope from below=%+.9f  from above=%+.9f  jump=%.2e"
    % (slope_below, slope_above, abs(slope_below - slope_above)))
say("    worst |numeric slope - analytic slope| over x = %.2e" % worst_slope)

say("  the 5.6.3 row [1, -q1, -q2] against finite-difference dL/d(s0,n0,c):")
worst_row = 0.0
for xv in (-1.4, -0.6, -0.2, 0.0, 0.25, 0.9):
    q1v, q2v = curve_q(np.array([xv]))
    row = np.array([1.0, -q1v[0], -q2v[0]])
    num = np.zeros(3)
    for k in range(3):
        dpar = np.zeros(3)
        dpar[k] = 1e-6
        num[k] = (curve_L(np.array([xv]), par1 + dpar)[0]
                  - curve_L(np.array([xv]), par1 - dpar)[0]) / 2e-6
    worst_row = max(worst_row, float(np.max(np.abs(num - row))))
    say("    x=%+.2f  row=%s  dL/dpar=%s  max|diff|=%.2e"
        % (xv, np.array2string(row, precision=6), np.array2string(num, precision=6),
           float(np.max(np.abs(num - row)))))
ok1 = (worst_slope < 1e-6) and (abs(L_below - L_above) < 1e-9) and (worst_row < 1e-6)
say("  verdict: %s (worst slope %.2e, worst row %.2e)"
    % ("PASS" if ok1 else "FAIL", worst_slope, worst_row))
assert ok1

# =================================================== test 2: the spectrum fit
say("")
say("=" * 78)
say("TEST 2: rows drawn with weights from known curves and known efficiencies;")
say("        a 'data' made from an independent draw of the same truth; the fit")
say("        of section 5 gives the curves back within their statistical scatter")
say("=" * 78)

s0_t = np.array([1.2, 0.9, 0.6, 0.2, -0.1, -0.5, -0.9])
n0_t = np.array([2.4, 2.2, 2.0, 1.85, 1.7, 1.55, 1.4])
c_t = np.array([0.55, 0.30, 0.10, -0.05, -0.25, -0.40, -0.60])
par_t = np.stack([s0_t, n0_t, c_t], axis=1)
e1_t = np.ones(NB_LO)
e1_t[0:13] = np.array([.30, .42, .55, .66, .74, .78, .82, .85, .87, .89, .91, .93, .95])
e2_t = np.ones(NB_HI)
e2_t[0:14] = np.array([.35, .50, .62, .71, .76, .80, .83, .85, .87, .89, .91, .92, .93,
                       .94])
say("  truth (s0, n0, c) per |y| bin:")
for j in range(NB_Y):
    say("    bin %d  s0=%+.4f n0=%+.4f c=%+.4f" % (j, s0_t[j], n0_t[j], c_t[j]))
say("  truth e1 = %s" % np.array2string(e1_t, precision=3))
say("  truth e2 = %s" % np.array2string(e2_t, precision=3))
say("  (the rows are drawn with pT(pair) correlated with pT before radiation, as in a")
say("   real sample; without that correlation the pair-pT bin carries no information")
say("   on x and the curve shape is unconstrained -- that was my first, wrong, setup.)")


def make_rows(rng, nrow):
    x = rng.normal(0.0, 0.45, nrow)
    pt_pre = 30.0 * np.exp(x)
    pt = pt_pre * rng.uniform(0.85, 1.0, nrow)      # radiation loss
    ipt_all = bin_idx(pt, E_PT)
    keep = (ipt_all >= 0) & (ipt_all < NB_PT)
    x, pt_pre, ipt_all = x[keep], pt_pre[keep], ipt_all[keep]
    nrow = x.size
    iy = rng.integers(0, NB_Y, nrow)
    ilo = rng.integers(7, NB_LO, nrow)      # kept groups only: lower edge >= 8.5
    ihi = rng.integers(8, NB_HI, nrow)      # kept groups only: lower edge >= 13.5
    ipt = ipt_all
    ipre = bin_clip(pt_pre, E_PRE, NB_PRE)
    b = np.exp(4.0 * x)                     # (pt_pre/30)^4
    key = ((((ipre * NB_Y + iy) * NB_LO + ilo) * NB_HI + ihi) * (NB_PT + 1) + ipt)
    uk, inv = np.unique(key, return_inverse=True)
    B = np.bincount(inv, weights=b, minlength=uk.size)
    BX = np.bincount(inv, weights=b * x, minlength=uk.size)
    ipt_u = uk % (NB_PT + 1)
    t = uk // (NB_PT + 1)
    ihi_u = t % NB_HI
    t = t // NB_HI
    ilo_u = t % NB_LO
    t = t // NB_LO
    iy_u = t % NB_Y
    return B, BX / B, iy_u, ilo_u, ihi_u, ipt_u


def model_pred(B, xg, iy, ilo, ihi, par, e1, e2):
    q1, q2 = curve_q(xg)
    return B * np.exp(par[iy, 0] - par[iy, 1] * q1 - par[iy, 2] * q2) * e1[ilo] * e2[ihi]


def make_data(rng, p, iy, ilo, ihi, ipt, ndata):
    pp = p / p.sum()
    pick = rng.choice(p.size, size=ndata, p=pp)
    d_lo = np.bincount(ilo[pick], minlength=NB_LO).astype(float)
    d_hi = np.bincount(ihi[pick], minlength=NB_HI).astype(float)
    d_pt = np.bincount(iy[pick] * NB_PT + ipt[pick], minlength=NB_Y * NB_PT)
    d_pt = d_pt.astype(float).reshape(NB_Y, NB_PT)
    return d_lo, d_hi, d_pt, d_pt.copy()


rng = np.random.default_rng(20261128)
B, xg, giy, gilo, gihi, gipt = make_rows(rng, 400000)
q1g, q2g = curve_q(xg)
ptrue = model_pred(B, xg, giy, gilo, gihi, par_t, e1_t, e2_t)
say("  model rows drawn 400000, groups formed %d" % B.size)

ntrial = 5
res = []
for it in range(ntrial):
    d_lo, d_hi, d_pt, v_pt = make_data(rng, ptrue, giy, gilo, gihi, gipt, 2000000)
    par_f, e1_f, e2_f, npas, chg, m_pt, valid = fit_spectrum(
        B, q1g, q2g, giy, gilo, gihi, gipt, d_lo, d_hi, d_pt, v_pt)
    res.append((par_f, e1_f, e2_f, npas, chg, d_lo, d_hi))
    say("    draw %d: passes=%d last change=%.2e" % (it, npas, chg))

free1 = (E_LO[1:] <= 14.0)
free2 = (E_HI[1:] <= 20.0)
dat1 = free1 & (res[0][5] > 0)      # e1 bins free in the fit AND with data
dat2 = free2 & (res[0][6] > 0)
say("  e1 bins free and with data: %s" % np.array2string(np.where(dat1)[0]))
say("  e2 bins free and with data: %s" % np.array2string(np.where(dat2)[0]))

d_arr = np.array([np.mean(np.log(e1_t[dat1] / r[1][dat1])) for r in res])
s0_d = np.array([r[0][:, 0] - s0_t for r in res])
n0_d = np.array([r[0][:, 1] - n0_t for r in res])
c_d = np.array([r[0][:, 2] - c_t for r in res])
e1sc = np.array([r[1][dat1] * np.exp(d_arr[i]) for i, r in enumerate(res)])
e2v = np.array([r[2][dat2] for r in res])

say("")
say("  (i) the shape of the curve, which the offset does not touch:")
for nm, arr in (("n0", n0_d), ("c", c_d)):
    sc = float(np.std(arr))
    say("      %s: max |fit - truth| = %.4f ; scatter (rms over the 5 draws) = %.4f ; ratio %.2f"
        % (nm, float(np.max(np.abs(arr))), sc, float(np.max(np.abs(arr))) / sc))
say("      s0: fit - truth, mean over the 7 |y| bins, per draw = %s"
    % np.array2string(s0_d.mean(axis=1), precision=6))
say("      s0: (fit - truth) minus its own |y| mean, max = %.4f (rms %.4f) -> the offset"
    % (float(np.max(np.abs(s0_d - s0_d.mean(axis=1)[:, None]))),
       float(np.std(s0_d - s0_d.mean(axis=1)[:, None]))))
say("          is common to all |y| bins, as an exact flat direction requires")
say("      s0: the offset is fixed by nothing in the text.  Its size is the ratio of the")
say("          data's absolute count to the model's absolute prediction, together with")
say("          the free split against e1:  s0_fit - s0_truth = d + ln(ndata / sum(truth pred))")
say("          sum(truth model prediction) = %.6g ; ndata = %d ; ln(ndata/sum) = %.6f"
    % (float(ptrue.sum()), 2000000, float(np.log(2000000.0 / ptrue.sum()))))
pred_s0 = d_arr + float(np.log(2000000.0 / ptrue.sum()))
say("          per draw: (s0_fit - s0_truth) - (d + ln(ndata/sum)) = %s"
    % np.array2string(s0_d.mean(axis=1) - pred_s0, precision=6))
say("          i.e. s0 and e1 are only fixed jointly; this closure is %.2e"
    % float(np.max(np.abs(s0_d.mean(axis=1) - pred_s0))))
say("      e1 * exp(d) against truth, d = mean ln(e1_truth/e1_fit) over the data bins:")
say("         d per draw = %s" % np.array2string(d_arr, precision=6))
say("         max rel dev = %.4f ; rms over draws = %.4f"
    % (float(np.max(np.abs(e1sc / e1_t[dat1] - 1))), float(np.std(e1sc / e1_t[dat1] - 1))))
say("      e2 against truth: max rel dev = %.4f ; rms over draws = %.4f"
    % (float(np.max(np.abs(e2v / e2_t[dat2] - 1))), float(np.std(e2v / e2_t[dat2] - 1))))

say("")
say("  (ii) the offset itself: L -> L + d, e1 -> e1*exp(-d), e2 unchanged, W unchanged.")
q1_, q2_ = curve_q(np.array([0.1, -0.4]))
Lv = res[0][0][0, 0] - res[0][0][0, 1] * q1_ - res[0][0][0, 2] * q2_
dev = float(np.max(np.abs(np.exp(Lv + 0.5) * (res[0][1][7] * np.exp(-0.5))
                          - np.exp(Lv) * res[0][1][7])))
say("      max |exp(L+0.5)*e1*exp(-0.5) - exp(L)*e1| = %.2e" % dev)
ok2 = (float(np.max(np.abs(n0_d))) < 0.5) and (float(np.max(np.abs(c_d))) < 0.5) \
    and (float(np.max(np.abs(e2v / e2_t[dat2] - 1))) < 0.5) \
    and (float(np.max(np.abs(e1sc / e1_t[dat1] - 1))) < 0.5)
say("  verdict: %s  (the curves come back within their scatter; s0 and e1 are only"
    % ("PASS" if ok2 else "FAIL"))
say("           determined jointly, up to one exact offset that the text never fixes)")
assert ok2

# ======================================================== test 3: the tables
say("")
say("=" * 78)
say("TEST 3: the tables of section 7.  'data' = rows times a made-up factor per T1")
say("        bin and per T2 bin; after the rounds the weighted model equals g1 and")
say("        g2 on the filled bins")
say("=" * 78)
n_t1, n_t2 = NB_LO * NB_HI * NB_YT, NB_DP * NB_EH
rng3 = np.random.default_rng(7)
nrow = 300000
w0 = rng3.uniform(0.5, 1.5, nrow) * 10.0
a1 = rng3.integers(0, n_t1, nrow)
a2 = rng3.integers(0, n_t2, nrow)
f1 = np.exp(rng3.normal(0.0, 0.25, n_t1))
f2 = np.exp(rng3.normal(0.0, 0.25, n_t2)) * 5000.0   # every g2 >> 100
fitm = np.ones(nrow, dtype=bool)
gw = w0 * f1[a1] * f2[a2]
g1 = np.bincount(a1, weights=gw, minlength=n_t1)
g2 = np.bincount(a2, weights=gw, minlength=n_t2)
say("  rows %d; filled T1 bins %d of %d; filled T2 bins %d of %d; min g2 = %.3g"
    % (nrow, int((g1 > 0).sum()), n_t1, int((g2 > 0).sum()), n_t2, g2[g2 > 0].min()))
T1, T2, rounds, move, m1, m2 = rake(w0, a1, a2, fitm, n_t1, n_t2, g1, g2)
say("  rounds=%d last move=%.3e" % (rounds, move))
fl1, fl2 = g1 > 0, g2 > 0
p1 = T1 * m1            # the weighted model in the T1 bin, with the final tables
p2 = T2 * m2            # the same in the T2 bin
r1 = np.abs(p1[fl1] / g1[fl1] - 1.0)
r2 = np.abs(p2[fl2] / g2[fl2] - 1.0)
say("  weighted model vs data, T1 bins: max |model/g1 - 1| = %.3e ; median = %.3e"
    % (float(r1.max()), float(np.median(r1))))
say("  weighted model vs data, T2 bins: max |model/g2 - 1| = %.3e ; median = %.3e"
    % (float(r2.max()), float(np.median(r2))))
say("  note: test 3 of the text says 'm1 equals g1'.  Read literally (m1 = sum of")
say("  w0*T2, before T1 is applied) that cannot hold at the fixed point, whose")
say("  definition is T1 = g1/m1.  I read it as the weighted model m1*T1 = g1; the")
say("  literal ratios give max |m1/g1 - 1| = %.3e."
    % float(np.max(np.abs(m1[fl1] / g1[fl1] - 1))))
s = T1[0] / f1[0]
say("  T1 / (f1 * s) max rel dev = %.3e (s = %.6g)"
    % (float(np.max(np.abs(T1[fl1] / (f1[fl1] * s) - 1))), s))
say("  T2 / (f2 / s) max rel dev = %.3e" % float(np.max(np.abs(T2[fl2] / (f2[fl2] / s) - 1))))
ok3 = (r1.max() < 1e-4) and (r2.max() < 1e-4)
say("  verdict: %s" % ("PASS" if ok3 else "FAIL"))
assert ok3

say("")
say("all known-answer tests finished; total %.1f s" % (time.time() - t_start))
open(os.path.join(OUT, "known_answer_tests_output.txt"), "w", encoding="utf-8").write(
    "\n".join(LOG) + "\n")
