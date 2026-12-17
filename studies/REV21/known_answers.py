"""Known-answer tests of section 9, run before touching the real inputs."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

out = []
def p(*a):
    s = " ".join(str(x) for x in a)
    out.append(s)
    print(s)

t0 = time.time()
p("REV21 known-answer tests  (all numbers on made-up inputs)")
p("bin edges actually used:")
p("  E_LO (%d) " % (I.E_LO.size - 1), I.E_LO.tolist())
p("  E_HI (%d) " % (I.E_HI.size - 1), I.E_HI.tolist())
p("  PT   (%d) " % (I.PT.size - 1), I.PT.tolist())
p("  PRE  (%d) len" % (I.PRE.size - 1), I.PRE.size, "first", I.PRE[:2].tolist(), "last", I.PRE[-2:].tolist())
p("  Y    ", I.Y.tolist(), "  YT", I.YT.tolist())
p("  DP   ", I.DP.tolist())
p("  EH   ", I.EH.tolist())
p("  XL = ln(22/30) =", I.XL)
p("  bin_of([0,3.5,4,63.9,64,65], PT) =", I.bin_of(np.array([0., 3.5, 4., 63.9, 64., 65.]), I.PT).tolist(),
  "(expected -1 -1 -1 19 20 20: nothing below 10, 64 is outside)")
p("  bin_of([-1,3.5,1e12], E_LO, clipped) =", I.bin_of(np.array([-1., 3.5, 1e12]), I.E_LO, 21).tolist())

# ---------------------------------------------------------------- test 1
p("")
p("TEST 1: the curve of 5.1 is continuous at XL, with a continuous slope; the row of 5.6.3 is its")
p("        derivative with respect to (s0, n0, c) (finite differences)")
rng = np.random.default_rng(1)
e = 1e-6
cont = 0.0
slope_dev = 0.0
fd_dev = 0.0
for _ in range(50):
    s0, n0, c = rng.normal(size=3) * 2.0
    Lc = I.curve_L(np.array([I.XL]), s0, n0, c)[0]
    Lm = I.curve_L(np.array([I.XL - e]), s0, n0, c)[0]
    Lp = I.curve_L(np.array([I.XL + e]), s0, n0, c)[0]
    cont = max(cont, abs(Lm - Lc), abs(Lp - Lc))
    sm = (Lc - Lm) / e
    sp = (Lp - Lc) / e
    slope_dev = max(slope_dev, abs(sm - sp) / max(1.0, abs(sp)))
    for x in rng.uniform(-1.0, 1.5, size=5):
        row = I.curve_drow(np.array([x]))[0]
        def L(ch_s0, ch_n0, ch_c):
            return I.curve_L(np.array([x]), s0 + ch_s0, n0 + ch_n0, c + ch_c)[0]
        h = 1e-6
        fd = np.array([(L(h, 0, 0) - L(-h, 0, 0)) / (2 * h),
                       (L(0, h, 0) - L(0, -h, 0)) / (2 * h),
                       (L(0, 0, h) - L(0, 0, -h)) / (2 * h)])
        fd_dev = max(fd_dev, float(np.max(np.abs(fd - row)) / max(1.0, np.max(np.abs(fd)))))
p("  max |L(XL +- 1e-6) - L(XL)| = %.3e (expected O(1e-6), i.e. no jump)" % cont)
p("  max relative difference of the two one-sided slopes at XL = %.3e (expected < 1e-5)" % slope_dev)
p("  max relative deviation, finite differences of L vs the row of 5.6.3 = %.3e (expected < 1e-6)" % fd_dev)

# ---------------------------------------------------------------- test 2
p("")
p("TEST 2: groups made from known curves and known efficiencies; the 'data' are an independent")
p("        Poisson draw of the same truth; the fit of 5.6 must give the truth back")
p("        within the scatter of repeated fake data (20 realizations, xg spread 0.1 in x)")
rng = np.random.default_rng(20261129)
ipre, iy_g, ilo_g, ihi_g, ipt_g = np.meshgrid(
    np.arange(4), np.arange(I.N_Y), np.arange(7, I.N_LO), np.arange(8, I.N_HI),
    np.arange(I.N_PT), indexing="ij")
ipre = ipre.ravel(); iy_g = iy_g.ravel(); ilo_g = ilo_g.ravel()
ihi_g = ihi_g.ravel(); ipt_g = ipt_g.ravel()
ng = iy_g.size
B = rng.uniform(20.0, 40.0, size=ng)
xk = np.log(np.sqrt(I.PT[ipt_g] * I.PT[ipt_g + 1]) / 30.0)
xg = xk + rng.normal(0.0, 0.1, size=ng)
par_true = np.array([[2.0 + 0.1 * j, 3.0 + 0.2 * j, 0.6 + 0.05 * j] for j in range(I.N_Y)])
e1_true = np.ones(I.N_LO); e2_true = np.ones(I.N_HI)
for i in range(I.N_LO):
    if I.E_LO[i + 1] <= 14 and i >= 7:
        e1_true[i] = 1.0 + 0.05 * (i - 7)
for i in range(I.N_HI):
    if I.E_HI[i + 1] <= 20 and i >= 8:
        e2_true[i] = 1.0 - 0.03 * (i - 8)
sg = par_true[iy_g]
Wt = B * np.exp(I.curve_L(xg, sg[:, 0], sg[:, 1], sg[:, 2])) * e1_true[ilo_g] * e2_true[ihi_g]
d_lo_t = np.bincount(ilo_g, weights=Wt, minlength=I.N_LO)
d_hi_t = np.bincount(ihi_g, weights=Wt, minlength=I.N_HI)
flat = iy_g * I.N_PT + ipt_g
d_pt_t = np.bincount(flat, weights=Wt, minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT)
p("  groups %d, sum B %.4g, d_pt per valid bin %.3g .. %.3g" % (ng, B.sum(), d_pt_t.min(), d_pt_t.max()))
recs = []; e1s = []; e2s = []; passes = []
for seed in range(20):
    pr = np.random.default_rng(1000 + seed)
    d_lo = pr.poisson(d_lo_t).astype(float)
    d_hi = pr.poisson(d_hi_t).astype(float)
    d_pt = pr.poisson(d_pt_t).astype(float)
    f = I.fit_spectrum(B, xg, iy_g, ilo_g, ihi_g, ipt_g, d_lo, d_hi, d_pt, d_pt.copy())
    recs.append(f["par"]); e1s.append(f["e1"]); e2s.append(f["e2"])
    if seed < 3 or seed == 19:
        passes.append((f["passes"], f["change"]))
    if seed == 0:
        # full closure of the last fit on the data of that realization
        sg2 = f["par"][iy_g]
        Wf = B * np.exp(I.curve_L(xg, sg2[:, 0], sg2[:, 1], sg2[:, 2])) * f["e1"][ilo_g] * f["e2"][ihi_g]
        s1 = np.bincount(ilo_g, weights=Wf, minlength=I.N_LO)
        s2 = np.bincount(ihi_g, weights=Wf, minlength=I.N_HI)
        mpt = np.bincount(flat, weights=Wf, minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT)
        val = d_pt > 300
        p("  one fit: max |1 - sumW/d_lo| = %.3e ; max |1 - sumW/d_hi| = %.3e ; max |1 - m_pt/d_pt| = %.3e"
          % (float(np.max(np.abs(1 - s1[d_lo > 0] / d_lo[d_lo > 0]))),
             float(np.max(np.abs(1 - s2[d_hi > 0] / d_hi[d_hi > 0]))),
             float(np.max(np.abs(1 - mpt[val] / d_pt[val])))))
recs = np.array(recs); e1s = np.array(e1s); e2s = np.array(e2s)
sd = recs.std(axis=0, ddof=1)
bias = recs.mean(axis=0) - par_true
zb = bias / (sd / np.sqrt(20))
chi2 = float(np.sum(zb * zb))
p("  passes of the first 4 realizations (passes, last change):", passes)
p("  across-20-realization std of the 21 parameters (rows = |y| bins, cols = s0 n0 c):")
p(np.array2string(sd, precision=5))
p("  bias = mean(recovered) - truth:")
p(np.array2string(bias, precision=5))
p("  bias / (std/sqrt(20)) :")
p(np.array2string(zb, precision=2))
p("  max |bias/(std/sqrt20)| = %.2f (expected < 3) ; chi2 = %.2f on 21 dof" % (float(np.max(np.abs(zb))), chi2))
p("  worst single-realization |recovered-truth|/std over all 21x20 values = %.2f (expected < 5)"
  % float(np.max(np.abs(recs - par_true) / sd)))
p("  e1 (bins 7..13) across-realization std:", np.array2string(e1s[:, 7:14].std(axis=0, ddof=1), precision=5))
p("  e1 bias:", np.array2string(e1s[:, 7:14].mean(axis=0) - e1_true[7:14], precision=5))
p("  e2 (bins 8..13) across-realization std:", np.array2string(e2s[:, 8:14].std(axis=0, ddof=1), precision=5))
p("  e2 bias:", np.array2string(e2s[:, 8:14].mean(axis=0) - e2_true[8:14], precision=5))

# ---------------------------------------------------------------- test 3
p("")
p("TEST 3: tables - 'data' = rows times a made-up factor per T1 bin and per T2 bin;")
p("        after the rounds the weighted model must reproduce the data in every filled bin")
rng = np.random.default_rng(11)
nrow = 400000
t1_fill = rng.choice(I.N_LO * I.N_HI * I.N_YT, size=60, replace=False)
t2_fill = rng.choice(I.N_DP * I.N_EH, size=20, replace=False)
t1r = t1_fill[rng.integers(0, t1_fill.size, nrow)]
t2r = t2_fill[rng.integers(0, t2_fill.size, nrow)]
w0r = rng.uniform(0.5, 1.5, nrow)
f1 = np.ones(I.N_LO * I.N_HI * I.N_YT); f2 = np.ones(I.N_DP * I.N_EH)
f1[t1_fill] = rng.uniform(0.5, 2.0, t1_fill.size)
f2[t2_fill] = rng.uniform(0.5, 2.0, t2_fill.size)
contrib = w0r * f1[t1r] * f2[t2r]
g1 = np.bincount(t1r, weights=contrib, minlength=f1.size)
g2 = np.bincount(t2r, weights=contrib, minlength=f2.size)
rk = I.rake(w0r, t1r, t2r, g1, g2)
T1 = rk["T1"].ravel(); T2 = rk["T2"].ravel()
p("  rounds %d, last move %.3e" % (rk["rounds"], rk["move"]))
pred = w0r * T1[t1r] * T2[t2r]
m1 = np.bincount(t1r, weights=pred, minlength=T1.size)
m2 = np.bincount(t2r, weights=pred, minlength=T2.size)
p("  max |m1/g1 - 1| on the 60 filled T1 bins = %.3e" % float(np.max(np.abs(m1[t1_fill] / g1[t1_fill] - 1))))
p("  max |m2/g2 - 1| on the 20 filled T2 bins = %.3e" % float(np.max(np.abs(m2[t2_fill] / g2[t2_fill] - 1))))
p("  (expected at the level of the stop threshold 1e-4, not 1e-12: the loop stops when move < 1e-4)")
pair = T1[t1_fill][:, None] * T2[t2_fill][None, :]
pairf = f1[t1_fill][:, None] * f2[t2_fill][None, :]
p("  max |T1*T2/(f1*f2) - 1| on the 60x20 filled (T1,T2) pairs = %.3e"
  % float(np.max(np.abs(pair / pairf - 1))))
m1_plain = np.bincount(t1r, weights=w0r * T2[t2r], minlength=T1.size)
m2_plain = np.bincount(t2r, weights=w0r * T1[t1r], minlength=T2.size)
p("  the plain m1 of 7.1 (without T1) is g1/T1, not g1: max |T1*m1_plain/g1 - 1| = %.3e,"
  % float(np.max(np.abs(T1[t1_fill] * m1_plain[t1_fill] / g1[t1_fill] - 1))))
p("  max |T2*m2_plain/g2 - 1| = %.3e  (both ~1e-4); T1 itself spans %.3g .. %.3g"
  % (float(np.max(np.abs(T2[t2_fill] * m2_plain[t2_fill] / g2[t2_fill] - 1))),
     float(T1[t1_fill].min()), float(T1[t1_fill].max())))
p("  a bin with g1 = 0 must get T1 = 0: filled bins only here; empty bins: T1 = 0, T2 = 1 (n2 not ok)")

# ---------------------------------------------------------------- test 4
p("")
p("TEST 4: the target mass of 2.5")
rng = np.random.default_rng(3)
sb = rng.uniform(2.7, 2.9, 1000)
ss = np.sort(sb) + 2.0
t = I.target_masses(sb, ss)
p("  (a) same-sign masses = the sideband's own mass + 2.0, same number of pairs:")
p("      max |t - (mass + 2.0)| = %.3e (expected 0)" % float(np.max(np.abs(t - (sb + 2.0)))))
p("      max |t/(mass+2) - 1| = %.3e (expected 0)" % float(np.max(np.abs(t / (sb + 2.0) - 1))))
sb2 = np.array([2.80, 2.75, 2.75, 2.75, 2.71, 2.75, 2.90, 2.75, 2.75, 2.80])
ss2 = np.array([2.80, 2.81, 2.90, 2.95, 3.00, 2.86])
t2 = I.target_masses(sb2, ss2)
p("  (b) masses                ", sb2.tolist())
p("      target masses         ", np.array2string(t2, precision=6))
eq = np.nonzero(sb2 == 2.75)[0]
p("      the six equal masses 2.75 are at file positions", eq.tolist())
p("      their targets, in file order:", np.array2string(t2[eq], precision=6),
  "-> strictly increasing:", bool(np.all(np.diff(t2[eq]) > 0)),
  "(equal masses keep the order they have in the file)")
perm = rng.permutation(sb2.size)
t3 = I.target_masses(sb2[perm], ss2)
p("      after an arbitrary permutation of the file the multiset of targets is unchanged: %s"
  % bool(np.allclose(np.sort(t2), np.sort(t3))))
p("      (each position still gets its own rank; only the sorted rank determines t)")
sb3 = np.array([2.70, 2.75, 2.80, 2.85, 2.88, 2.95, 2.97, 2.99, 3.01, 3.03,
                3.05, 3.07, 3.09, 3.11, 3.13, 3.15, 3.17, 3.19, 3.21, 3.23])
t4 = I.target_masses(sb3, ss2)
ps = np.sort(ss2)
p("  (c) n = 20 sideband pairs, N = 6 same-sign points: q = 0.025 .. 0.975")
p("      constant beyond the first/last same-sign point: t[0] = %.6f, t[1] = %.6f (both = p[0] = %.6f);"
  % (t4[0], t4[1], ps[0]))
p("      t[19] = %.6f (= p[5] = %.6f)" % (t4[19], ps[5]))

# ---------------------------------------------------------------- test 5
p("")
p("TEST 5 (extra): the data weight v of 2.5 on a made-up sample with a known signal")
p("  window: 1000 signal + 400 background pairs; each sideband: 200 background pairs")
p("  B = 400 -> a_low = a_high = 0.5*400/200 = 1 -> sum of v over the window = 1000 exactly")
n_low = n_high = 200; Bk = 400.0
a_low = 0.5 * Bk / n_low; a_high = 0.5 * Bk / n_high
v = np.concatenate([np.ones(1400), -a_low * np.ones(n_low), -a_high * np.ones(n_high)])
p("  a_low = %.6f  a_high = %.6f  sum of v = %.6f (expected 1000)" % (a_low, a_high, v.sum()))
p("  variance sum of v^2 = %.6f (expected 1400 + 200 + 200 = 1800)" % float(np.sum(v * v)))

p("")
p("elapsed %.1f s" % (time.time() - t0))
with open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21\known_answer_tests_output.txt",
          "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
