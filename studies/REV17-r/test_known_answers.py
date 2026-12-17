# -*- coding: utf-8 -*-
"""Known-answer tests (README section 8), on numbers I make up."""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)

import common as C

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def inv_boost(e, px, py, pz, bx, by, bz, g, gp):
    """Inverse of common._boost: T(-b)."""
    bp = bx * px + by * py + bz * pz
    k = gp * bp + g * e
    return g * (e + bp), px + k * bx, py + k * by, pz + k * bz


def make_events(pt_pair, y_pair, phi_pair, m0, c, phi, mass=C.MUON_MASS):
    """Build the two lab muons from (c, phi) given in the CS rest frame."""
    pT = np.asarray(pt_pair, dtype=np.float64)
    yp = np.asarray(y_pair, dtype=np.float64)
    php = np.asarray(phi_pair, dtype=np.float64)
    m0 = np.broadcast_to(np.asarray(m0, dtype=np.float64), pT.shape).copy()
    c = np.asarray(c, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)

    pz = pT * np.sinh(yp)
    px = pT * np.cos(php)
    py = pT * np.sin(php)
    E = np.sqrt(m0 * m0 + pT * pT + pz * pz)

    b2 = (px * px + py * py + pz * pz) / (E * E)
    g = 1.0 / np.sqrt(1.0 - b2)
    gp = np.where(b2 > 0.0, (g - 1.0) / np.where(b2 > 0.0, b2, 1.0), 0.0)
    bx, by, bz = px / E, py / E, pz / E

    s = np.where(pz >= 0.0, 1.0, -1.0)
    one = np.ones_like(E)
    zero = np.zeros_like(E)
    a1x, a1y, a1z = C._boost(one, zero, zero, s, bx, by, bz, g, gp)
    a2x, a2y, a2z = C._boost(one, zero, zero, -s, bx, by, bz, g, gp)
    n1 = np.sqrt(a1x ** 2 + a1y ** 2 + a1z ** 2)
    n2 = np.sqrt(a2x ** 2 + a2y ** 2 + a2z ** 2)
    a1x, a1y, a1z = a1x / n1, a1y / n1, a1z / n1
    a2x, a2y, a2z = a2x / n2, a2y / n2, a2z / n2

    zx, zy, zz = a1x - a2x, a1y - a2y, a1z - a2z
    zn = np.sqrt(zx ** 2 + zy ** 2 + zz ** 2)
    zx, zy, zz = zx / zn, zy / zn, zz / zn
    xx, xy, xz = -(a1x + a2x), -(a1y + a2y), -(a1z + a2z)
    xn = np.sqrt(xx ** 2 + xy ** 2 + xz ** 2)
    xx, xy, xz = xx / xn, xy / xn, xz / xn
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx

    sth = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    lx = c * zx + sth * (np.cos(phi) * xx + np.sin(phi) * yx)
    ly = c * zy + sth * (np.cos(phi) * xy + np.sin(phi) * yy)
    lz = c * zz + sth * (np.cos(phi) * xz + np.sin(phi) * yz)
    ln = np.sqrt(lx ** 2 + ly ** 2 + lz ** 2)
    lx, ly, lz = lx / ln, ly / ln, lz / ln

    estar = m0 / 2.0
    pstar = np.sqrt(np.maximum(estar * estar - mass * mass, 0.0))
    # negative muon: +p*, positive: -p*
    en, pxn, pyn, pzn = inv_boost(estar, pstar * lx, pstar * ly, pstar * lz,
                                  bx, by, bz, g, gp)
    ep, pxp, pyp, pzp = inv_boost(estar, -pstar * lx, -pstar * ly, -pstar * lz,
                                  bx, by, bz, g, gp)
    return (pxn, pyn, pzn, en), (pxp, pyp, pzp, ep)


def to_ptetaphi(p):
    px, py, pz, e = p
    pt = np.sqrt(px * px + py * py)
    eta = np.arcsinh(pz / pt)
    phi = np.arctan2(py, px)
    return pt, eta, phi


def estimators(c, phi, sth, s2t):
    c2 = c * c
    return np.stack([
        4.0 - 10.0 * c2,
        5.0 * s2t * np.cos(phi),
        10.0 * sth * sth * np.cos(2.0 * phi),
        4.0 * sth * np.cos(phi),
        4.0 * c,
        5.0 * sth * sth * np.sin(2.0 * phi),
        5.0 * s2t * np.sin(phi),
        4.0 * sth * np.sin(phi),
    ], axis=0)


# ---------------------------------------------------------------- test 1a
say("TEST 1a: angles of events made in the pair rest frame come back unchanged.")
rng = np.random.default_rng(20261128)
n = 50000
pt_pair = np.exp(rng.uniform(np.log(1.0), np.log(60.0), n))
y_pair = rng.uniform(-2.4, 2.4, n)
phi_pair = rng.uniform(0.0, 2.0 * np.pi, n)
c_true = rng.uniform(-1.0, 1.0, n)
phi_true = rng.uniform(-np.pi, np.pi, n)
neg, pos = make_events(pt_pair, y_pair, phi_pair, 91.1876, c_true, phi_true)
p1 = to_ptetaphi(neg)
p2 = to_ptetaphi(pos)
c, phi, sth, s2t = C.angles(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
dc = np.max(np.abs(c - c_true))
dphi = np.max(np.abs(np.arctan2(np.sin(phi - phi_true), np.cos(phi - phi_true))))
say("  expected: cos(theta) and phi identical to those made; a ~1e-12 level max "
    "deviation is rounding.")
say("  came out: max |dc| = %.3e, max |dphi| = %.3e over %d events." % (dc, dphi, n))
say("  verdict: %s" % ("PASS" if (dc < 1e-9 and dphi < 1e-9) else "FAIL"))

# ---------------------------------------------------------------- test 1b
say("")
say("TEST 1b: the section 4.2 averages on events drawn from f give back the "
    "made-up coefficients.")
A_true = np.array([0.30, 0.04, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01])
# fmax on a fine grid
gc = np.linspace(-1.0, 1.0, 801)
gp_ = np.linspace(-np.pi, np.pi, 801)
GC, GP = np.meshgrid(gc, gp_, indexing="ij")
fmax = float(np.max(C.f_dist(GC.ravel(), GP.ravel(), A_true))) * 1.02
N = 400000
cc = rng.uniform(-1.0, 1.0, N)
pp = rng.uniform(-np.pi, np.pi, N)
fval = C.f_dist(cc, pp, A_true)
keep = rng.uniform(0.0, fmax, N) < fval
cc, pp = cc[keep], pp[keep]
say("  drawn %d events from f (acceptance %d of %d)." % (cc.size, cc.size, N))
pt2 = np.exp(rng.uniform(np.log(1.0), np.log(60.0), cc.size))
yp2 = rng.uniform(-2.4, 2.4, cc.size)
php2 = rng.uniform(0.0, 2.0 * np.pi, cc.size)
neg, pos = make_events(pt2, yp2, php2, 91.1876, cc, pp)
q1 = to_ptetaphi(neg)
q2 = to_ptetaphi(pos)
c2, phi2, sth2, s2t2 = C.angles(q1[0], q1[1], q1[2], q2[0], q2[1], q2[2])
est = estimators(c2, phi2, sth2, s2t2)
mean = est.mean(axis=1)
err = est.std(axis=1, ddof=1) / np.sqrt(est.shape[1])
ok = True
for i in range(8):
    z = (mean[i] - A_true[i]) / err[i]
    ok &= abs(z) < 5.0
    say("  A%d: made up %+.4f, came back %+.4f +- %.4f (stat), pull %+0.2f"
        % (i, A_true[i], mean[i], err[i], z))
say("  verdict: %s (all |pull| < 5)" % ("PASS" if ok else "FAIL"))

# ---------------------------------------------------------------- test 2
say("")
say("TEST 2: a pair with no transverse momentum: c = s tanh((eta_minus - "
    "eta_plus)/2) for massless muons.")
n2 = 200000
eta_m = rng.uniform(-2.5, 2.5, n2)
eta_p = rng.uniform(-2.5, 2.5, n2)
ptm = rng.uniform(5.0, 60.0, n2)
c2, phi2, sth2, s2t2 = C.angles(ptm, eta_m, np.zeros(n2), ptm, eta_p,
                                np.full(n2, np.pi), mass=0.0)
pz = ptm * np.sinh(eta_m) + ptm * np.sinh(eta_p)
s = np.where(pz >= 0.0, 1.0, -1.0)
expect = s * np.tanh((eta_m - eta_p) / 2.0)
d = np.max(np.abs(c2 - expect))
say("  expected: c = s tanh((eta_m - eta_p)/2) exactly.")
say("  came out: max |c - expected| = %.3e over %d events." % (d, n2))
say("  verdict: %s" % ("PASS" if d < 1e-12 else "FAIL"))

# ---------------------------------------------------------------- test 3
say("")
say("TEST 3: tables. Made-up rows, pair-draw = row (no smearing); the target is "
    "made from the same rows with a made-up smooth factor in the pair pT and a "
    "made-up factor below 30 GeV in the softer muon (one weight ft x fu on every "
    "row, so both marginals come from the same weighted rows).")
say("  expected: after the rounds the model histograms reproduce the targets and "
    "T/U come back as the made-up factors.")
n3 = 400000
pt3 = np.exp(rng.uniform(np.log(1.0), np.log(120.0), n3))
ay3 = rng.uniform(0.0, 2.4, n3)
sy3 = np.where(rng.uniform(0.0, 1.0, n3) < 0.5, -1.0, 1.0)
lo3 = rng.uniform(4.0, 45.0, n3)
hi3 = lo3 * (1.0 + rng.uniform(0.05, 1.5, n3))


def factor_t(pt):
    return 1.0 + 0.80 * np.exp(-((np.log1p(pt) - np.log1p(9.0)) / 0.9) ** 2)


def factor_u(u):
    return np.where(u < 30.0, 1.0 + 0.50 * np.exp(-((u - 6.0) / 2.0) ** 2), 1.0)


tb = C.tbin_of(pt3, np.abs(sy3 * ay3))
ub = C.ubin_of(lo3, hi3)
ft = factor_t(pt3)
fu = factor_u(lo3)
# The target is made from the same rows with the made-up weight ft x fu: both
# marginals come from the same weighted rows (README section 8, test 3).
wt3 = ft * fu
tgt_t = np.bincount(tb, weights=wt3, minlength=102).reshape(17, 6)
var_t = np.bincount(tb, weights=wt3 * wt3, minlength=102).reshape(17, 6)
tgt_u = np.bincount(ub, weights=wt3, minlength=150).reshape(15, 10)
var_u = np.bincount(ub, weights=wt3 * wt3, minlength=150).reshape(15, 10)
gx3 = np.log1p(pt3)
gy3 = np.abs(sy3 * ay3)
gu3 = ub
# nodes: bin means weighted with A = 1
xc = np.full((17, 6), np.nan)
yc = np.full(6, np.nan)
for i in range(17):
    for j in range(6):
        m = tb == (i * 6 + j)
        if m.any():
            xc[i, j] = gx3[m].mean()
        else:
            xc[i, j] = np.log1p(np.sqrt(max(C.T_PT_EDGES[i], 0.5)
                                        * min(C.T_PT_EDGES[i + 1], 300.0)))
for j in range(6):
    m = (C.clipbin(gy3, C.T_Y_EDGES) == j)
    yc[j] = gy3[m].mean() if m.any() else 0.5 * (C.T_Y_EDGES[j] + C.T_Y_EDGES[j + 1])
j0 = np.clip(np.searchsorted(yc, gy3, side="right") - 1, 0, 4)
fr = np.clip((gy3 - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0.0, 1.0)


def trow(gx, j0v, frv, t):
    out = np.empty_like(gx)
    for j in range(5):
        m = j0v == j
        if not m.any():
            continue
        ia = np.interp(gx[m], xc[:, j], t[:, j])
        ib = np.interp(gx[m], xc[:, j + 1], t[:, j + 1])
        out[m] = ia * (1.0 - frv[m]) + ib * frv[m]
    return out


t = np.ones((17, 6))
U = np.ones((15, 10))
for rnd in range(20):
    Tr = trow(gx3, j0, fr, t)
    w = Tr * U.reshape(-1)[gu3]
    hm = np.bincount(tb, weights=w, minlength=102).reshape(17, 6)
    sel = (tgt_t > 50.0) & (hm > 0.0)
    t[sel] = t[sel] * tgt_t[sel] / hm[sel]
    Tr = trow(gx3, j0, fr, t)
    w = Tr * U.reshape(-1)[gu3]
    hu = np.bincount(ub, weights=w, minlength=150).reshape(15, 10)
    freesel = np.zeros((15, 10), dtype=bool)
    freesel[C.U_FREE, :] = True
    upd = freesel & (hu > 0.0)
    U[upd] = U[upd] * np.maximum(tgt_u[upd], 0.0) / hu[upd]

Tr = trow(gx3, j0, fr, t)
w = Tr * U.reshape(-1)[gu3]
hm = np.bincount(tb, weights=w, minlength=102).reshape(17, 6)
hu = np.bincount(ub, weights=w, minlength=150).reshape(15, 10)


def closure_1d(tgt, model, var):
    s = tgt.sum() / model.sum()
    sel = tgt > 50.0
    return float(np.sum((tgt[sel] - s * model[sel]) ** 2 / np.maximum(var[sel], 1.0))), int(sel.sum())


chi_t = closure_1d(tgt_t.sum(axis=1), hm.sum(axis=1), var_t.sum(axis=1))
chi_y = closure_1d(tgt_t.sum(axis=0), hm.sum(axis=0), var_t.sum(axis=0))
chi_s = closure_1d(tgt_u.sum(axis=1), hu.sum(axis=1), var_u.sum(axis=1))
chi_h = closure_1d(tgt_u.sum(axis=0), hu.sum(axis=0), var_u.sum(axis=0))
say("  closure (pair pT, |y|, softer, harder): chi2 = %.2f / %d bins, %.2f / %d, "
    "%.2f / %d, %.2f / %d"
    % (chi_t[0], chi_t[1], chi_y[0], chi_y[1], chi_s[0], chi_s[1], chi_h[0], chi_h[1]))
# recovered factors: ratio of t to the mean factor in the bin (rows in the bin)
ratio_t = []
for i in range(17):
    for j in range(6):
        m = tb == (i * 6 + j)
        if m.sum() > 50:
            ratio_t.append(t[i, j] / ft[m].mean())
ratio_u = []
for i in range(11):
    for j in range(10):
        m = ub == (i * 10 + j)
        if m.sum() > 50:
            ratio_u.append(U[i, j] / fu[m].mean())
ratio_t = np.array(ratio_t)
ratio_u = np.array(ratio_u)
say("  recovered T / made-up factor over %d bins with >50 rows: mean %.4f, "
    "rms %.4f, min %.4f, max %.4f"
    % (ratio_t.size, ratio_t.mean(), ratio_t.std(), ratio_t.min(), ratio_t.max()))
say("  recovered U / made-up factor over %d free bins with >50 rows: mean %.4f, "
    "rms %.4f, min %.4f, max %.4f"
    % (ratio_u.size, ratio_u.mean(), ratio_u.std(), ratio_u.min(), ratio_u.max()))
say("  verdict: %s (closure chi2 per bin below 1 and recovered factors within 5%%)"
    % ("PASS" if (chi_t[0] / max(chi_t[1], 1) < 1 and chi_y[0] / max(chi_y[1], 1) < 1
                  and chi_s[0] / max(chi_s[1], 1) < 1 and chi_h[0] / max(chi_h[1], 1) < 1
                  and np.max(np.abs(ratio_t - 1.0)) < 0.05
                  and np.max(np.abs(ratio_u - 1.0)) < 0.05) else "FAIL"))

# ---------------------------------------------------------------- test 3b (extra)
say("")
say("TEST 3b (extra, not required by the README): same rows, but the two targets "
    "are made from inconsistent factors (target_T from ft only, target_U from fu "
    "only). This is not a single weighted dataset, so no product weight can match "
    "both marginals.")
tgt_t2 = np.bincount(tb, weights=ft, minlength=102).reshape(17, 6)
tgt_u2 = np.bincount(ub, weights=fu, minlength=150).reshape(15, 10)
t2 = np.ones((17, 6))
U2 = np.ones((15, 10))
for rnd in range(20):
    w = trow(gx3, j0, fr, t2) * U2.reshape(-1)[gu3]
    hm = np.bincount(tb, weights=w, minlength=102).reshape(17, 6)
    sel = (tgt_t2 > 50.0) & (hm > 0.0)
    t2[sel] = t2[sel] * tgt_t2[sel] / hm[sel]
    w = trow(gx3, j0, fr, t2) * U2.reshape(-1)[gu3]
    hu = np.bincount(ub, weights=w, minlength=150).reshape(15, 10)
    upd = freesel & (hu > 0.0)
    U2[upd] = U2[upd] * np.maximum(tgt_u2[upd], 0.0) / hu[upd]
w = trow(gx3, j0, fr, t2) * U2.reshape(-1)[gu3]
hm = np.bincount(tb, weights=w, minlength=102).reshape(17, 6)
hu = np.bincount(ub, weights=w, minlength=150).reshape(15, 10)
r_t2, r_u2 = [], []
for i in range(17):
    for j in range(6):
        m = tb == (i * 6 + j)
        if m.sum() > 50 and tgt_t2[i, j] > 50.0:
            r_t2.append(t2[i, j] / ft[m].mean())
for i in range(11):
    for j in range(10):
        m = ub == (i * 10 + j)
        if m.sum() > 50 and tgt_u2[i, j] > 50.0:
            r_u2.append(U2[i, j] / fu[m].mean())
r_t2 = float(np.median(r_t2))
r_u2 = float(np.median(r_u2))
say("  came out: median T/ft = %.4f, median U/fu = %.4f (the shared normalisation "
    "drifts); hm/target median %.4f, hu/target (free) median %.4f."
    % (r_t2, r_u2, np.median(hm[tgt_t2 > 50] / tgt_t2[tgt_t2 > 50]),
       np.median(hu[freesel & (tgt_u2 > 50)] / tgt_u2[freesel & (tgt_u2 > 50)])))
say("  reading: with inconsistent marginals the tables land on a compromise and "
    "the individual factors do not come back; the product still follows the "
    "targets where it can. This says what the algorithm does, not a failure of it.")

with open(os.path.join(OUT, "known_answer_tests_output.txt"), "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
say("")
say("written: known_answer_tests_output.txt")
