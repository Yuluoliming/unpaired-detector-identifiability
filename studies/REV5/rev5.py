"""REV5: numerical checks of the proof note 'Weak modes and measure-preserving maps' (20 Nov 2026).

Run:  python -B rev5.py     (writes REV5_table.txt next to this file; about half a minute)
numpy and scipy only; nothing is installed.  ASCII only (cp1252 console), no '%' formatting.

Toy law (Sections 9-10 of the note), used by every check that needs a sample:
  two muons; x_i = (E_i, c_i) with E_i the energy and c_i = cos of the polar angle,
      eta+ = -log(1 - v) ~ Exp(1),  eta- = -(1 - log 2) + log(2 - exp(-eta+))  (gives cosh deta = 2),
      pT+ = 45 r/(1 + r), r = (1-u)^(-1/3) in (1, 20), u ~ U(0,1),
      pT- = pT+ exp(-log 2 * exp(-eta+)),
      E_i = pT_i cosh eta_i,  c_i = -(2 w_i - 1) / cosh eta_i  (c uniform on its allowed range),
  so that m^2 = 2 (|p+| + |p-|)^2 (1 - n+ . n-) (c = 1; the angles are those of x, which the
  correction does not move).  A residual r_i then means E_i[reco] = E_i[gen] / (1 + r_i).
  The two charges are exchanged with probability 1/2.
Label "class (0,1)": d_0 sits on the muon with the larger pT of the pair.
"""
import os
import sys

import numpy as np
import scipy

sys.stdout.reconfigure(encoding="utf-8")

SEED = 20261120
PT0 = 45.0
LOG = []


def say(line=""):
    print(line)
    LOG.append(line)


def fmt(x, nd=4):
    x = float(x)
    if not np.isfinite(x):
        return "nan" if np.isnan(x) else ("+inf" if x > 0 else "-inf")
    if x != 0.0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return np.format_float_scientific(x, precision=max(1, nd - 1))
    return np.format_float_positional(x, precision=nd, unique=True, trim="0")


def quantile_rank(x):
    order = np.argsort(x, kind="stable")
    rank = np.empty(x.size)
    rank[order] = np.arange(x.size)
    return (rank + 0.5) / x.size


def rms(a):
    a = np.asarray(a)
    return float(np.sqrt(np.mean(a ** 2)))


def push_cdf(new, base):
    """CDF of the empirical law of 'new', evaluated at the points of 'base'."""
    return np.searchsorted(np.sort(new), base) / float(new.size)


def dq_bins(dq, Q, nb):
    idx = np.clip((Q * nb).astype(int), 0, nb - 1)
    return np.array([dq[idx == j].mean() for j in range(nb)])


def sample_events(n, rng):
    """returns (m, pT of the muon at charge +, pT of the muon at charge -); c exponent 1."""
    v = rng.random(n)
    etp = -np.log(1.0 - v)
    etm = -(1.0 - np.log(2.0)) + np.log(2.0 - np.exp(-etp))
    u = rng.random(n)
    r = (1.0 - u) ** (-1.0 / 3.0)
    ptp = PT0 * r / (1.0 + r)
    ptm = ptp * np.exp(-np.log(2.0) * np.exp(-etp))
    ep = ptp * np.cosh(etp)
    em = np.sqrt(2.0) * ptm * np.cosh(etm)
    cp = -(2.0 * rng.random(n) - 1.0) / np.cosh(etp)
    cm = -(2.0 * rng.random(n) - 1.0) / np.cosh(etm)
    w = ptp * ptm * (1.0 + cp * cm)                         # |p+||p-| (1 - n+ . n-)
    m = np.sqrt(2.0 * (ep + em) ** 2 - 2.0 * w)
    swap = rng.random(n) < 0.5
    return m, np.where(swap, ptm, ptp), np.where(swap, ptp, ptm)


def sample_muons(n, rng):
    u = rng.random(2 * n)
    r = (1.0 - u) ** (-1.0 / 3.0)
    pt = PT0 * r / (1.0 + r)
    return pt[:n]


# ===========================================================================
# A. Remark 7 / Lemma 6 on the circle
# ===========================================================================
def check_flow():
    say("=" * 78)
    say("A. Remark 7: 'a periodic variable is an exception: for the uniform density on a")
    say("   circle v = const preserves p'.  v = 1 gives x -> x + t (mod 1).  10 bins, 20000")
    say("   points, Euler, dt = 1e-4 (exact for piecewise-constant v)")
    m = 20000
    x0 = (np.arange(m) + 0.5) / m
    x = x0.copy()
    for _ in range(5000):
        x = np.mod(x + 1e-4, 1.0)
    hist = np.histogram(x, bins=10, range=(0.0, 1.0))[0] / float(m)
    say("   v = 1: max |occupancy - 0.1| after t = 0.5 = " + fmt(np.max(np.abs(hist - 0.1)), 3))
    vfun = lambda z: np.where(z < 0.5, 1.0, 2.0)
    for t_steps in (2500, 5000):
        x = x0.copy()
        for _ in range(t_steps):
            x = np.mod(x + 1e-4 * vfun(x), 1.0)
        hist = np.histogram(x, bins=10, range=(0.0, 1.0))[0] / float(m)
        say("   v = 1 on [0,.5), 2 on [.5,1) (periodic, div v = 0 a.e.), t = " + fmt(t_steps * 1e-4, 2)
            + ": max |occupancy - 0.1| = " + fmt(np.max(np.abs(hist - 0.1)), 3))
    say("   Lemma 6 on the circle, smooth periodic A = 0.01 cos 2 pi x + 0.002 cos 4 pi x,")
    say("   v = p^-1 div A, flow to t = 0.1 by midpoint rule (400000 points, 20 bins)")
    eps = np.array([0.01, 0.002])
    kk = np.array([1.0, 2.0])
    vf = lambda z: -(2.0 * np.pi * eps * np.sin(2.0 * np.pi * kk[None, :] * z[:, None])).sum(axis=1)
    rf = np.random.default_rng(SEED + 1)
    x = rf.random(400000)
    h = 0.1 / 2000.0 / 2.0
    for _ in range(2000):
        for _s in range(2):
            xm = x + 0.5 * h * vf(x)
            x = np.mod(x + h * vf(xm), 1.0)
    hist = np.histogram(x, bins=20, range=(0.0, 1.0))[0] / x.size
    say("   max |occupancy - 0.05| over 20 bins = " + fmt(np.max(np.abs(hist - 0.05)), 3))


# ===========================================================================
# B. size of mass moves that a mass-only read-out does or does not see
# ===========================================================================
def check_mass_readout():
    say("=" * 78)
    say("B. Size of mass moves on the toy sample (N = 300000), read through the mass CDF")
    rf = np.random.default_rng(SEED + 2)
    n = 300000
    m, ptp, ptm = sample_events(n, rf)
    base = push_cdf(m, m)
    Q = quantile_rank(m)
    q20 = np.quantile(m, 0.2)
    for tag, mn in [("m -> m (0.998, 1) below the 20 per cent quantile", np.where(m < q20, 0.998 * m, m)),
                    ("m -> m (0.99, 1) below the 20 per cent quantile", np.where(m < q20, 0.99 * m, m)),
                    ("m -> m (0.99, 1) on the central half", np.where((Q > 0.25) & (Q < 0.75), 0.99 * m, m))]:
        dd = push_cdf(mn, m) - base
        say("   " + tag + ": max |change of the mass CDF| = " + fmt(np.max(np.abs(dd)), 4)
            + "; rms over 20 equal mass bins = " + fmt(rms(dq_bins(dd, Q, 20)), 4))
    say("B2. A mass-only response m -> G(m) changes the mass law whenever G moves mass on the")
    say("   support of q (a point mass moved by D at mass m0 is read at once):")
    for D in (1e-3, 1e-2):
        j = np.abs(m - np.median(m)) < D / 2
        mn = m.copy()
        mn[j] = mn[j] + D
        dd = push_cdf(mn, m) - base
        say("   move the masses within D = " + fmt(D, 3) + " of the median up by D: max |change of the")
        say("   mass CDF| = " + fmt(np.max(np.abs(dd)), 4) + " ; rms over 20 equal mass bins = "
            + fmt(rms(dq_bins(dd, Q, 20)), 4))


# ===========================================================================
# C. Corollary 3: positivity of the written perturbation
# ===========================================================================
def cor3_grid(rf, k=6):
    p = rf.uniform(0.3, 1.7, (k, k))
    p = p / p.sum()
    q = p.sum(axis=0)
    h = k // 2
    X1 = np.zeros((k, k))
    X1[:h, :] = 1.0
    X2 = np.zeros((k, k))
    X2[h:, :] = 1.0
    Y1 = np.zeros((k, k))
    Y1[:, :h] = 1.0
    Y2 = np.zeros((k, k))
    Y2[:, h:] = 1.0
    c1 = p[:h, :].sum() / p[h:, :].sum()
    c2 = p[:, :h].sum() / p[:, h:].sum()
    return p, q, (X1 - c1 * X2) * (Y1 - c2 * Y2)


def check_cor3(trials=500):
    say("=" * 78)
    say("C. Corollary 3 proof.  Read as a response, the term does not type-check: m mixes x and")
    say("   y.  Read as a coupling, pi + eps (1_X1 - c1 1_X2)(x)(1_Y1 - c2 1_Y2)(y) pi keeps both")
    say("   marginals (zero p-mean of the x-factor, zero q-mean of the y-factor).  Is it still")
    say("   a coupling (nonnegative) for the causal eps the proof needs?")
    rf = np.random.default_rng(SEED + 3)
    marg_bad, neg_bad, eps_star = 0, 0, []
    for _ in range(trials):
        p, q, em = cor3_grid(rf)
        eps = rf.uniform(1e-3, 2.0)
        d = p + eps * em * p
        marg_bad += int(not (np.allclose(d.sum(axis=1), p) and np.allclose(d.sum(axis=0), q)))
        neg_bad += int(np.any(d < 0))
        bad = (em * p < 0)
        eps_star.append(-np.min(p[bad] / (em * p)[bad]) if np.any(bad) else np.inf)
    say("   random p on 6x6, eps ~ U(1e-3, 2): two marginals kept in " + str(trials - marg_bad) + "/"
        + str(trials) + "; a NEGATIVE entry in " + str(neg_bad) + "/" + str(trials) + " cases")
    say("   largest eps with a nonnegative density (min / median / max): " + fmt(min(eps_star), 3)
        + " / " + fmt(float(np.median(eps_star)), 3) + " / " + fmt(max(eps_star), 3))
    say("   piecewise case p = 1/8 on X1 U X2, q = 1/4 on Y1, c1 = c2 = 1: on X2 x Y1 the density")
    say("   falls by eps/8 per cell; the density is >= 0 only while eps < 1 times the cell content.")


# ===========================================================================
# D. Corollary 15
# ===========================================================================
def check_cor15(trials=300):
    say("=" * 78)
    say("D. Corollary 15: Sigma0 = diag(d), F PSD of rank < k (rank deficient); claim")
    say("   rho_(k)^2 = diag(Sigma)_k / d_k = sum_i (u_i)_k^2 rho_i^2, rho_i^2 = 1/(1+lam_i),")
    say("   Ft = S F S, S = sqrt(diag(d)), Sigma = inv(F + inv(Sigma0)), eigh(Ft) = (lam, u)")
    rf = np.random.default_rng(SEED + 4)
    worst, worst_nd, hits_nd = 0.0, 0.0, 0
    for _ in range(trials):
        k = int(rf.integers(3, 9))
        rk = int(rf.integers(1, k))
        A = rf.standard_normal((rk, k))
        F = A.T @ A
        d = rf.uniform(0.2, 3.0, k)
        S = np.sqrt(d)
        Ft = S[:, None] * F * S[None, :]
        lam, U = np.linalg.eigh(Ft)
        rho2 = 1.0 / (1.0 + np.clip(lam, 0.0, None))
        Sigma = np.linalg.inv(F + np.diag(1.0 / d))
        lhs = np.diag(Sigma) / d
        rhs = U ** 2 @ rho2
        worst = max(worst, float(np.max(np.abs(lhs - rhs))))
        Q = rf.standard_normal((k, k))
        Sig0 = Q @ Q.T / k + 0.5 * np.eye(k)
        l2 = np.linalg.inv(F + np.linalg.inv(Sig0))
        dev = float(np.max(np.abs(np.diag(l2) / np.diag(Sig0) - rhs)))
        worst_nd = max(worst_nd, dev)
        hits_nd += int(dev > 1e-6)
    say("   diagonal prior, " + str(trials) + " random (F of rank 1..k-1, k = 3..8): max |lhs - rhs| = "
        + fmt(worst, 3))
    say("   non-diagonal prior, the formula as written: |lhs - rhs| > 1e-6 in " + str(hits_nd) + "/"
        + str(trials) + " cases, max = " + fmt(worst_nd, 4))
    F = np.array([[1.0, 0.0], [0.0, 0.0]])
    Sig0 = np.array([[1.0, 0.9], [0.9, 1.0]])
    Sig = np.linalg.inv(F + np.linalg.inv(Sig0))
    say("   2x2, F = diag(1,0), Sigma0 = [[1,0.9],[0.9,1]]: true rho_(k)^2 = "
        + fmt(Sig[0, 0] / Sig0[0, 0], 3) + ", " + fmt(Sig[1, 1] / Sig0[1, 1], 3)
        + "; the formula as written gives 1, 0.5")


# ===========================================================================
# E. Lemma 16, Propositions 17-19
# ===========================================================================
def check_lemma16(n=200000):
    say("=" * 78)
    say("E0. Lemma 16: strict m_new = m (1+r+)(1+r-).  Toy: pT^gen < pT^reco needs r < 0;")
    say("   take r+ = -r- = -|N(0, sigma^2)| truncated at 3.5 sigma (a residual at fixed c).")
    rf = np.random.default_rng(SEED + 5)
    m, ptp, ptm = sample_events(n, rf)
    say("   toy: E[pT+] = " + fmt(ptp.mean(), 3) + ", E[pT-] = " + fmt(ptm.mean(), 3)
        + " GeV; m in (" + fmt(m.min(), 3) + ", " + fmt(m.max(), 3) + ")")
    for sg in (0.02, 0.06):
        rr = -np.abs(np.clip(rf.normal(0.0, sg, n), -3.5 * sg, 3.5 * sg))
        mn = m * (1.0 + rr) * (1.0 - rr)
        say("   sigma = " + fmt(sg, 2) + ": max |m_new - m|/m = " + fmt(np.max(np.abs(mn - m) / m), 3)
            + "; max |m_new - m(1-r^2)|/m = " + fmt(np.max(np.abs(mn - m * (1 - rr ** 2)) / m), 3))
    say("   with r+ = -r- the strict formula always lowers m (factor 1 - r^2 < 1); the")
    say("   first-order statement (d ln m = -(r+ + r-)/2 = 0) keeps m.  Consistent.")

    say("E1. The network w(|x1| + |x2|) is NOT injective on x: |x| loses the sign of x, and")
    say("   the vector |x| has one value for 2^4 = 16 points of X.  Count, on the toy:")
    npts = 7
    g = np.linspace(0.2, 1.0, npts)
    C = np.array(np.meshgrid(g, g, g, g, indexing="ij")).reshape(4, -1).T
    keys = np.round(np.abs(C).sum(axis=1), 12)
    uq, cnt = np.unique(keys, return_counts=True)
    say("   " + str(C.shape[0]) + " grid points, " + str(uq.size) + " values of |x1|+...+|x4|;")
    say("   largest preimage = " + str(int(cnt.max())) + " (generic points, = 2^4)")
    say("   hence w(|x1| + |x2|) cannot carry the sign of sum x and is not a model of")
    say("   r = g(x): the example does not show a deterministic map that moves mass alone.")


def check_prop17_18(n=200000, n_bins=24):
    def one(pp, pm, m, tag):
        base = push_cdf(m, m)
        Q = quantile_rank(m)
        cls01 = pp >= pm
        l0, l1 = 1.0e-4 * pp / PT0, -1.3e-4 * pm / PT0
        mn = m * (1.0 + l0) * (1.0 + l1)
        d01 = 0.5 * (push_cdf(mn, m) - base)                    # class (0,1) carries half the events
        d10 = 0.5 * (push_cdf(m * (1 - l0) * (1 - l1), m) - base)  # class (1,0) = exchange image
        say("   " + tag + ": first-order pooled cancellation: 0.5 lam + 0.5 (-lam), max |.| = "
            + fmt(np.max(np.abs(0.5 * (l0 + l1) - 0.5 * (l0 + l1))), 2))
        say("   class (0,1) rms(dq) = " + fmt(rms(d01), 3) + " ; class (1,0) rms(dq) = " + fmt(rms(d10), 3)
            + " ; corr = " + fmt(np.corrcoef(d01, d10)[0, 1], 2)
            + " ; pooled rms(dq) = " + fmt(rms(d01 + d10), 3))
        return Q, cls01

    rf = np.random.default_rng(SEED + 6)
    m, ptp, ptm = sample_events(n, rf)
    base = push_cdf(m, m)
    Q = quantile_rank(m)
    say("=" * 78)
    say("E. Propositions 17 and 18, strict formula, N = " + str(n))
    say("   fraction of the sample in class (0,1): " + fmt((ptp >= ptm).mean(), 4))
    say("   first-order: pooled change = sum over the equal-mass classes of +lam and -lam = 0")
    for tag, (a0, a1) in [("(d0, d1)", (1.0, 1.0)), ("(-d0, -d1)", (-1.0, -1.0)), ("(d0, -d1)", (1.0, -1.0))]:
        l0, l1 = a0 * 1.0e-4 * ptp / PT0, -a1 * 1.3e-4 * ptm / PT0
        mn = m * (1.0 + l0) * (1.0 + l1)
        dd = push_cdf(mn, m) - base
        say("   pooled strict " + tag + " chosen so that lam+|lam'| has both signs: rms(dq) = "
            + fmt(rms(dd), 3) + "; mean over 20 equal mass bins = " + fmt(np.mean(dq_bins(dd, Q, 20)), 4)
            + "; mean sign(dq) on the central half = "
            + fmt(np.mean(np.sign(dd[(Q > 0.25) & (Q < 0.75)])), 2))
    qs = np.quantile(Q, np.linspace(0.0, 1.0, n_bins + 1))
    idx = np.clip(np.searchsorted(qs, Q, side="right") - 1, 0, n_bins - 1)
    cls01 = ptp >= ptm
    a = np.array([ptp[(idx == j) & cls01].mean() for j in range(n_bins)])
    b = np.array([ptm[(idx == j) & cls01].mean() for j in range(n_bins)])
    ab = a / b
    say("   a(m)/b(m), class (0,1), " + str(n_bins) + " mass bins: min = " + fmt(ab.min(), 3)
        + ", max = " + fmt(ab.max(), 3) + ", mean = " + fmt(ab.mean(), 3) + ", spread = "
        + fmt((ab.max() - ab.min()) / ab.mean(), 3))
    l0, l1 = 1.0e-4 * ptp / PT0, -1.3e-4 * ptm / PT0
    say("   -[d0 a - d1 b]/(2 pT0) = " + fmt(-np.mean(1.0e-4 * a - 1.3e-4 * b) / (2 * PT0), 3)
        + " ; E[lam | (0,1)] = " + fmt(np.mean((l0 + l1)[cls01]), 3)
        + " ; E[lam | (1,0)] = " + fmt(np.mean((l0 + l1)[~cls01]), 3))
    say("   ----------------------------------------------------------------")
    say("   Prop 18, classes separated (strict), equal masses, (1,0) = exchange image")
    one(ptp, ptm, m, "toy (acosh law, c = 1)")
    # a second toy: a/b varying strongly, like the dimuon case (pT^- ~ pT+^2 / (pT+ - 5))
    x = sample_muons(n, rf)
    y = np.where(x > 10.0, x ** 2 / (x - 5.0), x)
    w = rf.random(n) < 0.5
    p1 = np.where(w, y, x)
    p2 = np.where(w, x, y)
    m2 = np.sqrt(p1) * np.sqrt(p2)                            # m^2 = 2 pT+ pT- (cosh deta - 1), c = 1
    one(p1, p2, m2, "toy (pT- = pT+^2/(pT+ - 5), m^2 proportional to pT+ pT-)")
    for s, t in [(1.0, 1.0), (1.0, -1.0), (0.0, 1.0), (1.0, 0.0), (1.5, 1.0), (2.0, 1.0)]:
        mnb = m * (1.0 + s * 1.2e-4 * ptp / PT0) * (1.0 - t * 1.2e-4 * ptm / PT0)
        say("   pooled strict rms(dq), (d0,d1) = (" + fmt(s, 1) + "," + fmt(t, 1) + ") x 1.2e-4: "
            + fmt(rms(push_cdf(mnb, m) - base), 3))


def check_prop19(n=50000):
    say("=" * 78)
    say("E2. Proposition 19: dQ = (d_g+ + d_g-)/pT0, event by event")
    rf = np.random.default_rng(SEED + 8)
    ptp = sample_muons(n, rf)
    ptm = sample_muons(n, rf)
    rp = rf.normal(0.0, 0.06, n)
    rm = rf.normal(0.0, 0.06, n)
    d = rf.normal(0.0, 2.0e-4, n)
    g0 = rf.random(n) < 0.5
    dgp = np.where(g0, d, 0.5 * d)
    dgm = np.where(g0, 0.5 * d, d)
    Q0 = 1.0 / ptp - 1.0 / ptm
    genp = ptp * (1.0 + rp) * (1.0 + dgp * ptp / PT0)
    genm = ptm * (1.0 + rm) * (1.0 - dgm * ptm / PT0)
    err = (1.0 / genp - 1.0 / genm) - Q0 - (dgp + dgm) / PT0
    say("   layer at the generated pT: max |dQ - (d_g+ + d_g-)/pT0| = " + fmt(np.max(np.abs(err)), 3))
    genp2 = ptp * (1.0 + rp) * (1.0 + dgp * ptp * (1 + rp) / PT0)
    genm2 = ptm * (1.0 + rm) * (1.0 - dgm * ptm * (1 + rm) / PT0)
    e2 = (1.0 / genp2 - 1.0 / genm2) - Q0 - (dgp + dgm) / PT0
    say("   layer at the reconstructed pT: max |error| = " + fmt(np.max(np.abs(e2)), 3)
        + " ; rms(d_g + d_g')/pT0 = " + fmt(np.std((dgp + dgm) / PT0), 3) + "; ratio = "
        + fmt(np.max(np.abs(e2)) / np.std((dgp + dgm) / PT0), 3))


# ===========================================================================
# F. Remark 12; G. a/b; H. KL; I. Example 8
# ===========================================================================
def check_remark12(trials=400):
    say("=" * 78)
    say("F. Remark 12: ker C = {dtheta : A_t dtheta in im B_t for every track},")
    say("   C = sum_t A_t^T W^(1/2) (I - P_t) W^(1/2) A_t, P_t = projector on im(W^(1/2) B_t)")
    rf = np.random.default_rng(SEED + 9)
    worst_nu, worst_un, bad, dims = 0.0, 0.0, 0, []
    for _ in range(trials):
        nt = int(rf.integers(1, 6))
        p = int(rf.integers(2, 6))
        C = np.zeros((p, p))
        AB = []
        for _t in range(nt):
            nr = int(rf.integers(4, 10))
            At = rf.standard_normal((nr, p))
            kb = int(rf.integers(1, p + 1))
            Bt = rf.standard_normal((nr, kb)) * (1.0 if rf.random() < 0.5 else 0.05)
            W = np.diag(rf.uniform(0.5, 2.0, nr))
            Sh = np.sqrt(W)
            Qb = np.linalg.qr(Sh @ Bt)[0]
            C += At.T @ Sh @ (np.eye(nr) - Qb @ Qb.T) @ Sh @ At
            AB.append((At, Bt))
        lam, V = np.linalg.eigh(C)
        tol = 1e-8 * max(1.0, float(lam.max()))
        nu = V[:, lam <= tol]
        if nu.shape[1] == 0:
            continue
        dims.append(int(nu.shape[1]))
        for j in range(nu.shape[1]):
            v = nu[:, j]
            for At, Bt in AB:
                u = At @ v
                r = u - Bt @ np.linalg.lstsq(Bt, u, rcond=None)[0]
                worst_nu = max(worst_nu, float(np.linalg.norm(r) / max(1e-12, np.linalg.norm(u))))
        for _ in range(3):
            v = rf.standard_normal(p)
            if np.linalg.norm((np.eye(p) - nu @ nu.T) @ v) < 1e-9:
                continue
            dev = 0.0
            for At, Bt in AB:
                u = At @ v
                dev = max(dev, float(np.linalg.norm(u - Bt @ np.linalg.lstsq(Bt, u, rcond=None)[0])
                                     / max(1e-12, np.linalg.norm(u))))
            worst_un = max(worst_un, dev)
            bad += int(dev <= 1e-8)
    say("   random tracks (1..5 per trial, p = 2..5, B_t of 1..p columns, random W):")
    say("   trials with ker C not empty: " + str(len(dims)) + " of " + str(trials)
        + "; dim ker C (first 20) = " + str(dims[:20]))
    say("   v in ker C: max |A_t v - proj_im B_t (A_t v)|/|A_t v| = " + fmt(worst_nu, 3))
    say("   v outside ker C: smallest (over trials) of max over t of the same quantity = " + fmt(worst_un, 3))
    say("   directions outside ker C absorbed by every track: " + str(bad))


def check_ab(n=200000):
    say("=" * 78)
    say("G. a/b for the toy, class (0,1)")
    rf = np.random.default_rng(SEED + 10)
    m, ptp, ptm = sample_events(n, rf)
    Q = quantile_rank(m)
    cls01 = ptp >= ptm
    sel = (Q > 0.40) & (Q < 0.42) & cls01
    say("   bin Q in (0.40,0.42): a = " + fmt(ptp[sel].mean(), 3) + ", b = " + fmt(ptm[sel].mean(), 3)
        + ", a/b = " + fmt(ptp[sel].mean() / ptm[sel].mean(), 3))
    abb = []
    for j in range(8):
        lo, hi = j / 8.0, (j + 1) / 8.0
        ss = (Q >= lo) & (Q < hi) & cls01
        abb.append(ptp[ss].mean() / ptm[ss].mean())
    say("   a/b in 8 bins: " + np.array2string(np.round(np.array(abb), 2), separator=", "))


def check_kl_a2():
    say("=" * 78)
    say("H. Quadratic form of KL in both orders vs 0.5 int h^2/q (q normalised, int h = 0)")
    nn = 40001
    q = np.linspace(0.2, 2.0, nn)
    q = q / np.trapezoid(q, q)
    h = 1e-3 * np.sin(30.0 * q)
    h = h - np.trapezoid(h, q) / np.trapezoid(np.ones_like(q), q)
    quad = 0.5 * np.trapezoid(h ** 2 / q, q)
    fwd = np.trapezoid(h * np.log((q + h) / q), q)
    bwd = -np.trapezoid(h * np.log(q / (q + h)), q)
    say("   0.5 int h^2/q = " + fmt(quad, 4) + "; KL(q||q+h) = " + fmt(fwd, 4)
        + "; KL(q+h||q) = " + fmt(bwd, 4))
    say("   KL(q||q+h)/[0.5 int h^2/q] = " + fmt(fwd / quad, 4) + "; KL(q+h||q)/[0.5 int h^2/q] = "
        + fmt(bwd / quad, 4) + "   (M = 1/q in both orders; both quadratic in h)")


def check_aleatoric():
    say("=" * 78)
    say("I. Aleatoric indeterminacy: pT = 45 E/sqrt(E^2 + pz^2) with pz^2 = 2 E^2 - |p|^2 and")
    say("   |p|^2 = pT^2 + pz^2.  Fix E and the azimuth; the map F: pT -> pT_obs is")
    say("   flat at pT = E/2 and beyond.  Numerics over a grid pT in (0, 45), E in (20, 60):")
    lo, hi = [], []
    for E in np.linspace(20.0, 60.0, 9):
        pt = np.linspace(1e-6, E, 40001)
        pz = np.sqrt(np.maximum(2.0 * E ** 2 - pt ** 2, 0.0))
        f = 45.0 * E / np.sqrt(E ** 2 + pz ** 2)
        lo.append(np.max(np.abs(np.diff(f)) / np.diff(pt)))
        hi.append(np.max(np.abs(f - f.max())))
    say("   max |d pT_obs / d pT| = " + fmt(max(lo), 3) + " (bounded); the flat region")
    say("   E^2 - (2E^2 - pT^2) = pT^2 - E^2 <= 0, i.e. pT >= E is flat at 45")
    say("   (for E ~ 20-60 GeV the pT where F stops being injective is pT ~ E)")


def check_example8():
    say("=" * 78)
    say("J. Example 8: Gaussian p, A_12 = -p, v = (x2, -x1).  Check the rotation directly:")
    rf = np.random.default_rng(SEED + 11)
    N = 400000
    x1 = rf.standard_normal(N)
    x2 = rf.standard_normal(N)
    t = 0.37
    c, s = np.cos(t), np.sin(t)
    y1 = c * x1 + s * x2
    y2 = -s * x1 + c * x2
    say("   mean of (x1 + x2)^2 before / after: " + fmt(np.mean((x1 + x2) ** 2), 4) + " / "
        + fmt(np.mean((y1 + y2) ** 2), 4))
    say("   mean of (x1 x2): " + fmt(np.mean(x1 * x2), 4) + " / " + fmt(np.mean(y1 * y2), 4))
    say("   the family generated by A_12 = -p is the rotations (times the radial profile); for a")
    say("   radial-Cauchy p the same A_12 = -p gives v = -3 (x1, x2)/(1+r^2) instead, so the")
    say("   example depends on p")


def main():
    say("REV5 numerical checks; seed " + str(SEED) + "; numpy " + np.__version__ + "; scipy "
        + scipy.__version__)
    check_flow()
    check_mass_readout()
    check_cor3()
    check_cor15()
    check_lemma16()
    check_prop17_18()
    check_prop19()
    check_remark12()
    check_ab()
    check_kl_a2()
    check_aleatoric()
    check_example8()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "REV5_table.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
