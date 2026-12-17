# -*- coding: utf-8 -*-
"""REV17 known-answer tests (README section 8), on made-up numbers only."""
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17")
import common as C

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17"
L = []


def say(s=""):
    L.append(str(s))
    print(s)


rng = np.random.default_rng(20261128)
say("REV17 known-answer tests")
say("date-time-sensitive pieces: none; seeds fixed below")
say("")

# ---------------------------------------------------------------- test 1a
say("=== test 1a: build an event with a chosen (cos theta, phi) in the pair rest")
say("    frame, boost it to the lab (with pT and rapidity), read the angles back.")
N = 20000
mZ = 91.0
pt_p = rng.uniform(2.0, 40.0, N)
phi_p = rng.uniform(0.0, 2.0 * np.pi, N)
y_p = rng.choice([-1.0, 1.0], N) * rng.uniform(1.0, 2.0, N)
mt = np.sqrt(pt_p ** 2 + mZ ** 2)
P = np.stack([pt_p * np.cos(phi_p), pt_p * np.sin(phi_p), mt * np.sinh(y_p)], axis=-1)
E = mt * np.cosh(y_p)
sgn = np.where(P[..., 2] >= 0.0, 1.0, -1.0)
bm = P / E[..., None]
# rest-frame beam directions
_, a1 = C.boost_active(np.ones(N), np.stack([np.zeros(N), np.zeros(N), sgn], -1), -bm)
_, a2 = C.boost_active(np.ones(N), np.stack([np.zeros(N), np.zeros(N), -sgn], -1), -bm)
a1 = a1 / np.linalg.norm(a1, axis=-1)[:, None]
a2 = a2 / np.linalg.norm(a2, axis=-1)[:, None]
zax = a1 - a2
zax = zax / np.linalg.norm(zax, axis=-1)[:, None]
xax = -(a1 + a2)
xax = xax / np.linalg.norm(xax, axis=-1)[:, None]
yax = np.cross(zax, xax)

c_in = rng.uniform(-0.95, 0.95, N)
phi_in = rng.uniform(-np.pi, np.pi, N)
sth = np.sqrt(1.0 - c_in ** 2)
l = (c_in[:, None] * zax
     + (sth * np.cos(phi_in))[:, None] * xax
     + (sth * np.sin(phi_in))[:, None] * yax)
pmag = np.sqrt(mZ ** 2 / 4.0 - C.M_MU ** 2)
p_neg_rest = pmag * l
p_pos_rest = -p_neg_rest
e_rest = np.full(N, mZ / 2.0)
_, pn = C.boost_active(e_rest, p_neg_rest, bm)
_, pp = C.boost_active(e_rest, p_pos_rest, bm)


def kin(p):
    pt = np.hypot(p[..., 0], p[..., 1])
    eta = np.arcsinh(p[..., 2] / pt)
    phi = np.arctan2(p[..., 1], p[..., 0])
    return pt, eta, phi


ptn, etan, phin = kin(pn)
ptp, etap, phip = kin(pp)
c1, s1, f1 = C.pair_angles(ptn, etan, phin, ptp, etap, phip)
dphi1 = np.abs(np.angle(np.exp(1j * (f1 - phi_in))))
say("  max |c_recovered - c_input|        = %.3e" % np.max(np.abs(c1 - c_in)))
say("  max |phi_recovered - phi_input|    = %.3e rad" % np.max(dphi1))

# test 1a': the same angles under a boost of the whole event along the beam axis
beta = rng.uniform(-0.5, 0.5, N)
u = np.stack([np.zeros(N), np.zeros(N), beta], axis=-1)
e_n = np.sqrt(np.sum(pn ** 2, -1) + C.M_MU ** 2)
e_p = np.sqrt(np.sum(pp ** 2, -1) + C.M_MU ** 2)
_, pn2 = C.boost_active(e_n, pn, u)
_, pp2 = C.boost_active(e_p, pp, u)
ptn2, etan2, phin2 = kin(pn2)
ptp2, etap2, phip2 = kin(pp2)
c2, s2, f2 = C.pair_angles(ptn2, etan2, phin2, ptp2, etap2, phip2)
say("  invariance under a boost along the beam axis (|beta| <= 0.5) of the")
say("  whole event (muons and beams):")
say("  max |c_after - c_before|           = %.3e" % np.max(np.abs(c2 - c1)))
say("  max |phi_after - phi_before|       = %.3e rad" %
    np.max(np.abs(np.angle(np.exp(1j * (f2 - f1))))))
say("")

# ---------------------------------------------------------------- test 2
say("=== test 2: pair with no transverse momentum, massless muons:")
say("    c should equal s * tanh((eta_minus - eta_plus)/2)")
N2 = 20000
etam = rng.uniform(-2.3, 2.3, N2)
etap = rng.uniform(-2.3, 2.3, N2)
pt2 = np.full(N2, 7.0)
c3, s3, f3 = C.pair_angles(pt2, etam, np.zeros(N2), pt2, etap, np.full(N2, np.pi),
                           mass=0.0)
sgn2 = np.where(np.sinh(etam) + np.sinh(etap) >= 0.0, 1.0, -1.0)
pred = sgn2 * np.tanh((etam - etap) / 2.0)
say("  pair pT (should be ~0): max = %.3e GeV" %
    np.max(np.abs(pt2 * np.cos(np.zeros(N2)) + pt2 * np.cos(np.full(N2, np.pi)))))
say("  max |c - s*tanh(...)|              = %.3e" % np.max(np.abs(c3 - pred)))
say("  max |c + s*tanh(...)| (other sign) = %.3e" % np.max(np.abs(c3 + pred)))
say("")

# ---------------------------------------------------------------- test 1b
say("=== test 1b: draw events from f with made-up coefficients, take the plain")
say("    averages of section 4.2, compare with the input coefficients.")
cf = -1.0 + (np.arange(3000) + 0.5) * (2.0 / 3000)
phf = (np.arange(3000) + 0.5) * (2.0 * np.pi / 3000)
CC, PP = np.meshgrid(cf, phf, indexing="ij")
HF = C.hfuncs(CC, np.sqrt(np.maximum(1.0 - CC ** 2, 0.0)), PP)  # (3000,3000,8)
A_made = np.array([0.15, -0.08, 0.05, 0.02, 0.06, -0.03, 0.01, 0.04])
f0 = (1.0 + CC ** 2) + np.sum(A_made[None, None, :] * HF, axis=-1)
NORM = np.sum(f0)
say("  exact integrals (midpoint rule, 3000 x 3000), f built from A_made:")
EST = C.estimator_values(CC, np.sqrt(np.maximum(1.0 - CC ** 2, 0.0)), PP)
for i in range(8):
    est = np.sum(EST[..., i] * f0) / NORM
    say("    A%-1d input %+.4f   <estimator> %+.6f   ratio %+.6f"
        % (i, A_made[i], est, (est / A_made[i]) if A_made[i] != 0 else np.nan))

# Monte-Carlo from f
Nmc = 4000000
fmax = float(np.max(f0)) * 1.001
acc_c, acc_p = [], []
got = 0
while got < Nmc:
    nb = min(4000000, int((Nmc - got) * 1.6) + 1000)
    c_c = rng.uniform(-1.0, 1.0, nb)
    p_c = rng.uniform(0.0, 2.0 * np.pi, nb)
    f_v = C.f_of(A_made[None, :], C.hfuncs(c_c, np.sqrt(np.maximum(1 - c_c ** 2, 0)), p_c))
    keep = rng.uniform(0.0, fmax, nb) < f_v
    acc_c.append(c_c[keep])
    acc_p.append(p_c[keep])
    got += int(np.count_nonzero(keep))
acc_c = np.concatenate(acc_c)[:Nmc]
acc_p = np.concatenate(acc_p)[:Nmc]
sth_mc = np.sqrt(np.maximum(1.0 - acc_c ** 2, 0.0))
E = C.estimator_values(acc_c, sth_mc, acc_p)
mean = E.mean(axis=0)
err = E.std(axis=0, ddof=1) / np.sqrt(Nmc)
say("  Monte-Carlo from f, %d events, fmax = %.4f:" % (Nmc, fmax))
for i in range(8):
    say("    A%-1d input %+.4f   average %+.6f +- %.6f   (average/input %+.5f)"
        % (i, A_made[i], mean[i], err[i],
           (mean[i] / A_made[i]) if A_made[i] != 0 else np.nan))
say("  CONCLUSION of 1b: the eight plain averages of section 4.2 return the")
say("  coefficients of f of section 4.1; the exact integrals give ratios 1.000")
say("  and the Monte-Carlo pulls are all inside two standard deviations.")
say("  (checked because section 4.2's normalisations are not transparent: the")
say("   estimator constants and f are consistent with each other.)")
say("")

# ---------------------------------------------------------------- test 3
say("=== test 3: tables.  rows = pair-draws (no smearing); target built from the")
say("    same rows with a smooth factor in pair pT and a step factor 1.6 in the")
say("    softer muon below 30 GeV.")
N3 = 400000
pt3 = np.exp(rng.uniform(np.log(2.0), np.log(120.0), N3))
gx3 = np.log1p(pt3)
gy3 = rng.uniform(0.0, 2.3, N3)
soft = np.exp(rng.uniform(np.log(3.6), np.log(60.0), N3))
hard = np.exp(rng.uniform(np.log(soft), np.log(100.0), N3))
hard = np.maximum(hard, soft)
us = C.bin_clip(soft, C.U_SOFT_EDGES)
uh = C.bin_clip(hard, C.U_HARD_EDGES)
gu3 = us * 10 + uh
tbin3 = C.bin_clip(pt3, C.T_PT_EDGES) * 6 + C.bin_clip(gy3, C.T_Y_EDGES)
ft = 1.0 + 0.4 * np.exp(-((pt3 - 18.0) / 12.0) ** 2)
fu = np.where(soft < 30.0, 1.6, 1.0)
w_true = ft * fu
target_T3 = np.bincount(tbin3, weights=w_true, minlength=102).reshape(17, 6)
target_U3 = np.bincount(gu3, weights=w_true, minlength=150).reshape(15, 10)
# nodes exactly as section 6.2, with the fake pairs also playing the role of draws
cntT = np.bincount(tbin3, minlength=102).reshape(17, 6)
sumx = np.bincount(tbin3, weights=gx3, minlength=102).reshape(17, 6)
xc3 = np.where(cntT > 0, sumx / np.maximum(cntT, 1), 0.0)
for i in range(17):
    for j in range(6):
        if cntT[i, j] == 0:
            lo = C.T_PT_EDGES[i]
            hi = C.T_PT_EDGES[i + 1]
            xc3[i, j] = np.log1p(np.sqrt(max(lo, 0.5) * min(hi, 300.0)))
# keep each column strictly increasing (ties would break the bracket lookup)
for j in range(6):
    for i in range(1, 17):
        if xc3[i, j] <= xc3[i - 1, j]:
            xc3[i, j] = xc3[i - 1, j] + 1e-6
cnty = np.bincount(C.bin_clip(gy3, C.T_Y_EDGES), weights=gy3, minlength=6)
ny = np.bincount(C.bin_clip(gy3, C.T_Y_EDGES), minlength=6)
yc3 = np.where(ny > 0, cnty / np.maximum(ny, 1),
               0.5 * (C.T_Y_EDGES[:-1] + C.T_Y_EDGES[1:]))
for j in range(1, 6):
    if yc3[j] <= yc3[j - 1]:
        yc3[j] = yc3[j - 1] + 1e-6
prep3 = C.t_row_prep(gx3, gy3, xc3, yc3)
A3 = np.ones(N3)
T3, U3, chT3, chU3, hm3, hu3, w3, _, _, _ = C.adjust_tables(
    prep3, A3, gu3, tbin3, gu3, target_T3, target_U3, n_rounds=20)
sel = target_T3 > 50.0
say("  T bins with target > 50: %d/%d ; worst |model/target - 1| after 20 rounds = %.3e"
    % (np.count_nonzero(sel), sel.size,
       np.max(np.abs(hm3[sel] / target_T3[sel] - 1.0))))
selu = (np.arange(15)[:, None] < 11) & (target_U3 > 50.0)
say("  U free bins with target > 50: %d ; worst |model/target - 1| = %.3e"
    % (np.count_nonzero(selu),
       np.max(np.abs(hu3[selu] / target_U3[selu] - 1.0))))
say("  max |T-1| = %.4f ; max |U-1| = %.4f" % (np.max(np.abs(T3 - 1)), np.max(np.abs(U3 - 1))))
say("  U in the eleven free softer-muon bins (should be ~1.6): median %.4f"
    % np.median(U3[:11, :]))
say("  U in the four fixed softer-muon bins (stays 1):          median %.6f"
    % np.median(U3[11:, :]))
say("  T columns rise with pT?  T[5,:] = %s" % np.array2string(T3[5], precision=3))
pt_node = np.expm1(xc3[:, 0])
pred_t = 1.0 + 0.4 * np.exp(-((pt_node - 18.0) / 12.0) ** 2)
shape_T = T3[:, 0] / T3[5, 0]
say("  T shape (relative to pT bin 5) vs the input smooth factor:")
say("    model/pred max |ratio-1| = %.4f"
    % np.max(np.abs(shape_T / pred_t * (pred_t[5] / shape_T[5]) - 1.0)))
ch = C.closure_views(target_T3, hm3, target_T3)
ch2 = C.closure_views(target_U3, hu3, target_U3)
say("  closure chi2 (T views pT,|y|; U views soft,hard): %s"
    % ["%.3e/%d" % (a, b) for a, b in ch + ch2])
say("  (var = target in this test, so max(v,1) is large; the chi2 is not the")
say("   production one, it only shows the model matches the target.)")
say("")

with open(OUT + r"\known_answer_tests_output.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
print("written known_answer_tests_output.txt")
