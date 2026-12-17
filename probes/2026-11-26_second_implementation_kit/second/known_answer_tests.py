# -*- coding: utf-8 -*-
"""Known-answer tests of g3second.py.  None of them uses the kit's inputs."""
import os
import sys
import math
import importlib.util

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3second as g  # noqa: E402  (sets the thread limits before numpy is imported)
import numpy as np  # noqa: E402
from scipy import optimize  # noqa: E402

RESULTS = []


def record(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print("[%s] %s : %s" % ("PASS" if ok else "FAIL", name, detail))


def make_arrays(pairs, weights=None, draws_per_pair=1):
    """pairs: list of (muon_first, muon_second); a muon = dict(q, pt, eta, phi, r, center, eta_reco, phi_reco)."""
    n = len(pairs)
    keys = dict(q="q", pt="pt_gen", eta="eta_gen", phi="phi_gen", r="r", center="center",
                eta_reco="eta_reco", phi_reco="phi_reco")
    out = {}
    for short, full in keys.items():
        out[full] = np.array([p[0][short] for p in pairs] + [p[1][short] for p in pairs], dtype=np.float64)
    out["q"] = out["q"].astype(np.int8)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    out["weight"] = w
    out["n_pair_draws"] = np.int64(n)
    out["n_generator_pairs"] = np.int64(n)
    out["draws_per_pair"] = np.int64(draws_per_pair)
    out["sum_of_pair_weights"] = np.float64(w.sum())
    return out


def muon(q, pt, eta, phi, r=0.0, center=0.0, eta_reco=None, phi_reco=None):
    return dict(q=q, pt=pt, eta=eta, phi=phi, r=r, center=center,
                eta_reco=eta if eta_reco is None else eta_reco,
                phi_reco=phi if phi_reco is None else phi_reco)


# ---------------------------------------------------------------------------
def test_mass():
    m = g.MU_MASS
    # back to back in phi, eta = 0, equal pT: M^2 = 4 (p^2 + m^2)
    got = float(g.pair_mass(np.array([45.0]), np.array([0.0]), np.array([0.3]),
                            np.array([45.0]), np.array([0.0]), np.array([0.3 - math.pi]))[0])
    want = 2.0 * math.sqrt(45.0 ** 2 + m * m)
    ok1 = abs(got - want) < 1e-10
    # general case against M^2 = 2 m^2 + 2 (E1 E2 - p1.p2) written out with math
    pt1, e1, f1, pt2, e2, f2 = 31.7, 0.83, 1.1, 52.4, -1.62, -2.2
    E1 = math.sqrt(pt1 ** 2 * math.cosh(e1) ** 2 + m * m)
    E2 = math.sqrt(pt2 ** 2 * math.cosh(e2) ** 2 + m * m)
    dot = pt1 * pt2 * (math.cos(f1 - f2) + math.sinh(e1) * math.sinh(e2))
    want2 = math.sqrt(2 * m * m + 2 * (E1 * E2 - dot))
    got2 = float(g.pair_mass(np.array([pt1]), np.array([e1]), np.array([f1]),
                             np.array([pt2]), np.array([e2]), np.array([f2]))[0])
    ok2 = abs(got2 - want2) < 1e-10
    # collinear muons at rest-frame limit: same direction, same pT -> M = 2 m
    got3 = float(g.pair_mass(np.array([5.0]), np.array([0.2]), np.array([0.4]),
                             np.array([5.0]), np.array([0.2]), np.array([0.4]))[0])
    ok3 = abs(got3 - 2 * m) < 1e-6
    record("T1 mass", ok1 and ok2 and ok3, "diffs %.2e %.2e %.2e" % (got - want, got2 - want2, got3 - 2 * m))


def test_layer():
    theta = np.zeros(12)
    # g0: a, kappa, c, s, d, eps
    theta[:6] = [1e-3, 0.1, 2e-3, 5e-4, 1e-3, 9e-3]
    theta[6:] = [-2e-3, -0.2, 1e-3, -3e-3, 4e-3, 4.5e-3]
    f = lambda **k: float(g.layer_residual(theta, np.array([k["r"]]), np.array([k["center"]]),
                                           np.array([k["q"]]), np.array([k["pt"]]), np.array([k["eta"]]),
                                           np.array([math.cos(k["phi"])]), np.array([math.sin(k["phi"])]))[0])
    # g0 muon, phi = 0, q = +1, pT = 45: by hand 0.002 + 1.1 * 0.008 + (0.002 + 0.001) + 0.001 - 0.0002
    got1 = f(r=0.01, center=0.002, q=1.0, pt=45.0, eta=0.5, phi=0.0)
    want1 = 0.0146
    # g1 muon, phi = pi / 2, q = -1, pT = 90, eta = -1.7:
    # 0.002 + 0.8 * 0.008 - 2 * (-0.003 + 0.004) - 0.002 - 0.0045 / 90
    got2 = f(r=0.01, center=0.002, q=-1.0, pt=90.0, eta=-1.7, phi=math.pi / 2)
    want2 = 0.002 + 0.8 * 0.008 - 2.0 * (0.001) - 0.002 - 0.00005
    # |eta| >= 2.4: untouched; |eta| = 1.2 exactly belongs to g1
    got3 = f(r=0.01, center=0.002, q=1.0, pt=45.0, eta=2.4, phi=0.0)
    got4 = f(r=0.0, center=0.0, q=1.0, pt=45.0, eta=1.2, phi=0.0)
    want4 = (1e-3 + 4e-3) - 2e-3 - 4.5e-3 / 45.0
    # theta = 0 is the identity
    got5 = float(g.layer_residual(np.zeros(12), np.array([0.0371]), np.array([0.004]), np.array([-1.0]),
                                  np.array([20.0]), np.array([0.1]), np.array([0.3]), np.array([0.2]))[0])
    ok = (abs(got1 - want1) < 1e-15 and abs(got2 - want2) < 1e-15 and got3 == 0.01
          and abs(got4 - want4) < 1e-15 and abs(got5 - 0.0371) < 1e-17)
    record("T2 layer formula", ok, "%.3e %.3e %s %.3e %.3e" % (got1 - want1, got2 - want2, got3 == 0.01,
                                                              got4 - want4, got5 - 0.0371))


def test_grid_against_cells_py():
    path = os.path.normpath(os.path.join(HERE, "..", "..", "..", r"C:\Users\AhrixMarin\Desktop\otus_program\src",
                                         "otus_fastsim", "anchors", "cells.py"))
    spec = importlib.util.spec_from_file_location("cells_readonly", path)
    cells = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(cells)
    rng = np.random.default_rng(101)
    n = 200000
    pt1 = np.exp(rng.uniform(math.log(2.0), math.log(400.0), n))
    pt2 = np.exp(rng.uniform(math.log(2.0), math.log(400.0), n))
    eta1 = rng.uniform(-2.6, 2.6, n)
    eta2 = rng.uniform(-2.6, 2.6, n)
    # exact edges too
    pt1[:6] = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
    pt2[:6] = pt1[:6]
    eta1[:6] = [0.0, 0.6, 1.2, 1.8, 2.4, -0.6]
    eta2[:6] = eta1[:6]
    mine = g.grid_cell(pt1, eta1, pt2, eta2)
    theirs = cells.assign(pt1, eta1, pt2, eta2)["cell"]
    same = bool(np.array_equal(mine, theirs))
    ok_lists = (tuple(cells.cell_index(i, j) for i, j in cells.ONIA_CELLS) == g.RESONANCE["J"]["cells"]
                and set(g.RESONANCE["Z"]["cells"]) <= set(cells.cell_index(i, j) for i, j in cells.Z_CELLS))
    record("T3 grid = cells.assign", same and ok_lists,
           "200000 random pairs identical: %s ; cell lists consistent: %s ; valid fraction %.3f"
           % (same, ok_lists, float(np.mean(mine >= 0))))


def test_binning_by_hand():
    pi = math.pi
    pairs = [
        # 0: + first, barrel-barrel, cell 4 (position 0), phi bin 6, class 0 -> (0*12+6)*4+0 = 24
        (muon(+1, 45.0, 0.3, 0.1), muon(-1, 45.0, -0.5, 0.1 - pi)),
        # 1: - first.  + muon at reco eta 1.5 (endcap), - muon at 1.0: class 2; mean |eta| 1.25, mean pT 45
        #    -> cell 14 (position 4); phi of + muon -3.0 -> bin 0 -> (4*12+0)*4+2 = 194
        (muon(-1, 45.0, 1.0, -3.0 + pi), muon(+1, 45.0, 1.5, -3.0)),
        # 2: the layer groups by generator eta, the class by reco eta: + muon gen eta 1.19 (g0), reco 1.21 (class
        #    group 1); mean |eta| = (1.21 + 0.5) / 2 = 0.855 -> ieta 1; pT 32.8 -> ipt 3 -> cell 8 (position 1);
        #    mass = 2 * 32.8 * cosh(0.855) = 91.07; phi 3.1 -> bin 11; class 2 -> (1*12+11)*4+2 = 94
        (muon(+1, 32.8, 1.19, 3.1, eta_reco=1.21), muon(-1, 32.8, -0.5, 3.1 - pi)),
        # 3: kernel residual <= -1.5 on one muon: dropped
        (muon(+1, 45.0, 0.3, 0.1, r=-1.5), muon(-1, 45.0, -0.5, 0.1 - pi)),
        # 4: reco |eta| >= 2.4: dropped
        (muon(+1, 45.0, 2.3, 0.1, eta_reco=2.4), muon(-1, 45.0, -2.0, 0.1 - pi)),
        # 5: mass outside the window (pT 30 + 30, back to back: about 62 GeV): dropped
        (muon(+1, 30.0, 0.3, 0.1), muon(-1, 30.0, -0.5, 0.1 - pi)),
        # 6: mean pT 39 -> ipt 3, mean |eta| 0.4 -> ieta 0 -> cell 3, not a Z cell: dropped although the mass
        #    2 * 39 * cosh(0.4) = 84.3 is inside the window
        (muon(+1, 39.0, 0.4, 0.1), muon(-1, 39.0, -0.4, 0.1 - pi)),
        # 7: phi above pi (float32 pi) goes into the last bin: + muon phi_reco = 3.1415927
        (muon(+1, 45.0, 0.3, 3.1415927), muon(-1, 45.0, -0.5, 3.1415927 - pi)),
    ]
    s = g.Sample(make_arrays(pairs), "Z")
    b, mass, x, w = s.entries(np.zeros(12))
    want_bins = [24, 194, 94, (0 * 12 + 11) * 4 + 0]
    ok = list(b) == want_bins
    # the layer's grouping uses the generator eta: kappa_g1 must not move pair 2's + muon (gen 1.19 -> g0)
    th = np.zeros(12)
    th[6] = 1e-2                         # a_g1
    b2, mass2, x2, w2 = s.entries(th)
    # entries: pair 0 (both g0) unchanged, pair 1 (gen eta 1.0 -> g0, 1.5 -> g1) changes, pair 2 (both g0) unchanged
    ok2 = (mass2[0] == mass[0]) and (mass2[2] == mass[2]) and (mass2[1] < mass[1])
    # A > 0 makes the reconstructed pT smaller: 1/pT(+) grows by exactly a / pT_gen
    ok3 = abs((x2[1] - x[1]) - 1e-2 / 45.0) < 1e-15
    # window ends: [81, 101)
    def one(ptv):
        ss = g.Sample(make_arrays([(muon(+1, ptv, 0.0, 0.1), muon(-1, ptv, 0.0, 0.1 - pi))]), "Z")
        return ss.entries(np.zeros(12))[1]
    p_lo = math.sqrt((81.0 / 2) ** 2 - g.MU_MASS ** 2)
    in_lo = one(np.nextafter(p_lo, 100.0) + 1e-12).size == 1
    out_lo = one(p_lo - 1e-9).size == 0
    p_hi = math.sqrt((101.0 / 2) ** 2 - g.MU_MASS ** 2)
    in_hi = one(p_hi - 1e-9).size == 1
    out_hi = one(p_hi + 1e-9).size == 0
    # residual after the layer <= -1: dropped (kappa stretches r = -0.95 around centre 0 to -1.045)
    sj = g.Sample(make_arrays([(muon(+1, 45.0, 0.3, 0.1, r=-0.5), muon(-1, 45.0, -0.5, 0.1 - pi, r=-0.5))]), "Z")
    th = np.zeros(12)
    th[1] = 1.0                          # kappa_g0 = 1 -> r' = -1
    ok4 = sj.entries(th)[0].size == 0
    record("T4 binning, class, window, validity", ok and ok2 and ok3 and in_lo and out_lo and in_hi and out_hi and ok4,
           "bins %s (want %s); group-by-gen-eta %s; sign of A %s; window %s %s %s %s; r'<=-1 dropped %s"
           % (list(b), want_bins, ok2, ok3, in_lo, out_lo, in_hi, out_hi, ok4))


def test_small_bin_statistics():
    pi = math.pi
    rs = [(0.00, 0.01), (0.02, -0.01), (-0.015, 0.03), (0.004, 0.004)]
    ws = [1.0, 2.0, 0.5, 1.25]
    pairs = []
    for i, (rp, rm) in enumerate(rs):
        mp, mm = muon(+1, 45.0, 0.3, 0.1, r=rp), muon(-1, 46.0, -0.5, 0.1 - pi, r=rm)
        pairs.append((mp, mm) if i % 2 == 0 else (mm, mp))
    s = g.Sample(make_arrays(pairs, weights=ws), "Z")
    b, mass, x, w = s.entries(np.zeros(12))
    mom = g.bin_moments(b, mass, x, w, s.n_bins, full=True)
    # by hand, with the other mass formula
    m = g.MU_MASS
    M, X = [], []
    for rp, rm in rs:
        p1, p2 = 45.0 / (1 + rp), 46.0 / (1 + rm)
        E1 = math.sqrt(p1 ** 2 * math.cosh(0.3) ** 2 + m * m)
        E2 = math.sqrt(p2 ** 2 * math.cosh(-0.5) ** 2 + m * m)
        dot = p1 * p2 * (math.cos(pi) + math.sinh(0.3) * math.sinh(-0.5))
        M.append(math.sqrt(2 * m * m + 2 * (E1 * E2 - dot)))
        X.append(1 / p1 - 1 / p2)
    M, X, W = np.array(M), np.array(X), np.array(ws)
    mean = (W * M).sum() / W.sum()
    mu2 = (W * (M - mean) ** 2).sum() / W.sum()
    var = mu2 * 4.0 / 3.0
    Q = (W * X).sum() / W.sum()
    mu3 = (W * (M - mean) ** 3).sum() / W.sum()
    mu4 = (W * (M - mean) ** 4).sum() / W.sum()
    vx = (W * (X - Q) ** 2).sum() / W.sum() * 4.0 / 3.0
    cmx = (W * (M - mean) * (X - Q)).sum() / W.sum()
    c2x = (W * ((M - mean) ** 2) * (X - Q)).sum() / W.sum()
    cov = g.per_entry_covariance(mom)[24]
    want = np.array([[var, mu3, cmx], [mu3, mu4 - var ** 2, c2x], [cmx, c2x, vx]])
    d = [mom["mean"][24] - mean, mom["var"][24] - var, mom["Q"][24] - Q]
    ok = (all(b == 24) and abs(d[0]) < 1e-11 and abs(d[1]) < 1e-12 and abs(d[2]) < 1e-17
          and np.allclose(cov, want, rtol=1e-9, atol=0) and mom["n"][24] == 4 and abs(mom["sw"][24] - 4.75) < 1e-14)
    # empty bin and one-entry bin
    s1 = g.Sample(make_arrays(pairs[:1]), "Z")
    mom1 = g.bin_moments(*s1.entries(np.zeros(12)), s1.n_bins)
    ok_small = (np.isfinite(mom1["mean"][24]) and np.isnan(mom1["var"][24]) and np.isnan(mom1["mean"][25])
                and np.isnan(mom1["var"][25]) and np.isnan(mom1["Q"][25]))
    record("T5 statistics of a hand-made weighted bin", ok and ok_small,
           "mean, var, Q diffs %.1e %.1e %.1e ; covariance block equal %s ; n = 0 and n = 1 give NaN where they must %s"
           % (d[0], d[1], d[2], np.allclose(cov, want, rtol=1e-9, atol=0), ok_small))


def test_variance_unbiased():
    rng = np.random.default_rng(202)
    sigma2 = 2.5 ** 2
    out = []
    ok = True
    for n in (2, 3, 5):
        nrep = 400000
        mass = 91.0 + 2.5 * rng.standard_normal(nrep * n)
        b = np.repeat(np.arange(nrep), n)
        mom = g.bin_moments(b, mass, np.zeros_like(mass), np.ones_like(mass), nrep)
        est = mom["var"].mean()
        se = mom["var"].std() / math.sqrt(nrep)
        out.append("n=%d: %.4f +- %.4f" % (n, est, se))
        ok &= abs(est - sigma2) < 4 * se
    record("T6 variance (divisor n - 1) unbiased on small bins", ok, "truth %.4f ; " % sigma2 + " ; ".join(out))


def test_per_entry_covariance_mc():
    rng = np.random.default_rng(303)

    def draw(size):
        gm = rng.gamma(3.0, 1.0, size)                    # skewed
        mass = 88.0 + gm
        x = 1e-3 * (0.5 * (gm - 3.0) + 0.2 * (gm - 3.0) ** 2 + rng.standard_normal(size))
        return mass, x

    n, nrep = 300, 30000
    mass, x = draw(n * nrep)
    b = np.repeat(np.arange(nrep), n)
    mom = g.bin_moments(b, mass, x, np.ones_like(mass), nrep)
    stats = np.stack([mom["mean"], mom["var"], mom["Q"]], axis=1)
    emp = np.cov(stats.T) * n
    mass, x = draw(6000000)
    mom = g.bin_moments(np.zeros(mass.size, dtype=np.int64), mass, x, np.ones_like(mass), 1, full=True)
    pred = g.per_entry_covariance(mom)[0]
    scale = np.sqrt(np.outer(np.diag(pred), np.diag(pred)))
    dev = (emp - pred) / scale
    ok = float(np.abs(dev).max()) < 0.04
    record("T7 one-entry covariance vs. scatter of 30000 replicas (n = 300)", ok,
           "largest |empirical - predicted| / sqrt(c_ii c_jj) = %.4f (limit 0.04); correlations predicted %.3f %.3f %.3f"
           % (float(np.abs(dev).max()), pred[0, 1] / scale[0, 1], pred[0, 2] / scale[0, 2], pred[1, 2] / scale[1, 2]))


# ---------------------------------------------------------------------------
def toy(seed, nbin=40, npar=12, jitter=0.0):
    rng = np.random.default_rng(seed)
    ns = 3 * nbin
    J0 = rng.standard_normal((ns, npar))
    S0 = rng.standard_normal(ns) * 3.0
    blocks = np.empty((nbin, 3, 3))
    for i in range(nbin):
        a = rng.standard_normal((3, 3))
        blocks[i] = (a @ a.T + 0.5 * np.eye(3)) * 0.01
    C, Cinv = g.block_diagonal(blocks)
    return rng, J0, S0, C, Cinv


def test_linear_toy():
    rng, J0, S0, C, Cinv = toy(404)
    npar = 12
    theta_star = rng.standard_normal(npar) * 0.3
    f = lambda th: S0 + J0 @ th
    steps = np.full(npar, 1e-2)
    J = g.central_difference(f, steps)
    okJ = np.allclose(J, J0, rtol=0, atol=1e-11)
    S_obs = f(theta_star)
    # (a) no prior
    res = g.fit(S_obs, f, J, C, Cinv, np.zeros((npar, npar)), np.ones(npar), 0.1, 5)
    rel = float(np.max(np.abs(res["theta"] - theta_star) / np.abs(theta_star)))
    record("T8 linear toy, no fluctuation, no prior: injected values come back", okJ and rel < 1e-8 and res["chi2"] < 1e-16,
           "largest relative difference %.2e (limit 1e-8); fits %d; chi2 %.1e; central differences exact %s"
           % (rel, res["n_fits"], res["chi2"], okJ))
    # (b) with a prior: theta_hat = (F + P^-1)^-1 F theta*
    width = np.abs(rng.standard_normal(npar)) * 0.05 + 0.01
    Pinv = np.diag(1.0 / width ** 2)
    F = J.T @ Cinv @ J
    want = np.linalg.solve(F + Pinv, F @ theta_star)
    res = g.fit(S_obs, f, J, C, Cinv, Pinv, np.ones(npar), 0.1, 5)
    shrink_got = res["theta"] - theta_star
    shrink_want = want - theta_star
    rel = float(np.max(np.abs(shrink_got - shrink_want) / np.abs(shrink_want)))
    record("T9 linear toy with a prior: shrinkage equals the closed form", rel < 1e-8,
           "largest relative difference of the shrinkage %.2e (limit 1e-8); fits %d" % (rel, res["n_fits"]))
    # (b2) expected centre with a second, different derivative: (J' C^-1 J2 + P^-1) m = J' C^-1 J2 theta*
    J2 = J0 + 0.05 * rng.standard_normal(J0.shape)
    f2 = lambda th: S0 + 0.1 + J2 @ th
    res = g.fit(f2(theta_star), f2, J, C, Cinv, Pinv, np.ones(npar), 1e-13, 200)
    X = J.T @ Cinv @ J2
    want = np.linalg.solve(X + Pinv, X @ theta_star)
    rel = float(np.max(np.abs(res["theta"] - want) / np.abs(want)))
    record("T10 expected centre in a linear toy with J2 != J: closed form", rel < 1e-8 and res["converged"],
           "largest relative difference %.2e (limit 1e-8); fits %d" % (rel, res["n_fits"]))
    # removed statistic: a NaN in S_obs must give the same answer as deleting that row by hand
    S_nan = S_obs.copy()
    S_nan[[4, 37]] = np.nan
    res = g.fit(S_nan, f, J, C, Cinv, Pinv, np.ones(npar), 0.1, 5)
    keep = np.isfinite(S_nan)
    Ck = np.linalg.inv(C[np.ix_(keep, keep)])
    Fk = J[keep].T @ Ck @ J[keep]
    want = np.linalg.solve(Fk + Pinv, Fk @ theta_star)
    rel = float(np.max(np.abs(res["theta"] - want) / np.abs(want)))
    record("T11 statistics that are not finite are removed", rel < 1e-8 and res["n_removed"] == 2,
           "largest relative difference %.2e; removed %d" % (rel, res["n_removed"]))


def test_quadratic_toy():
    rng, J0, S0, C, Cinv = toy(505)
    npar = 12
    ns = J0.shape[0]
    H = rng.standard_normal((ns, npar, npar)) * 0.15
    H = 0.5 * (H + H.transpose(0, 2, 1))
    f = lambda th: S0 + J0 @ th + 0.5 * np.einsum("iab,a,b->i", H, th, th)
    theta_star = rng.standard_normal(npar) * 0.2
    width = np.full(npar, 0.5)
    Pinv = np.diag(1.0 / width ** 2)
    J = g.central_difference(f, np.full(npar, 1e-3))
    F, A, Ainv, V_stat = g.information(J, J, Cinv, Pinv)
    sigma = np.sqrt(np.diag(V_stat))
    S_obs = f(theta_star)
    r5 = g.fit(S_obs, f, J, C, Cinv, Pinv, sigma, 0.1, 5)
    r200 = g.fit(S_obs, f, J, C, Cinv, Pinv, sigma, 1e-8, 200)
    grad = lambda th: J.T @ Cinv @ (S_obs - f(th)) - Pinv @ th
    sol = optimize.root(grad, np.zeros(npar), tol=1e-12, method="hybr")
    sol = optimize.root(grad, sol.x, tol=1e-12, method="hybr")
    diff = float(np.max(np.abs(r200["theta"] - sol.x) / sigma))
    # chi2 convention: last computed S plus J times the last move
    k = r5["n_fits"]
    prev = r5["thetas"][k - 2] if k >= 2 else np.zeros(npar)
    resid = S_obs - (f(prev) + J @ (r5["theta"] - prev))
    chi2_want = float(resid @ Cinv @ resid)
    ok = (r5["converged"] and r5["n_fits"] <= 5 and r200["converged"] and sol.success and diff < 1e-6
          and abs(r5["chi2"] - chi2_want) <= 1e-9 * max(1.0, chi2_want))
    record("T12 toy with a known quadratic term: stopping rule, fixed point = root", ok,
           "stopped after %d fits (limit 5); to 1e-8 in %d fits; |fixed point - root| / sigma = %.1e (limit 1e-6); "
           "chi2 convention %.6g vs %.6g" % (r5["n_fits"], r200["n_fits"], diff, r5["chi2"], chi2_want))


def test_vm_and_vstat():
    rng, J0, S0, C, Cinv = toy(606)
    npar = 12
    ns = J0.shape[0]
    width = np.full(npar, 0.2)
    Pinv = np.diag(1.0 / width ** 2)
    J = J0
    J2 = J0 + 0.03 * rng.standard_normal(J0.shape)
    F, A, Ainv, V_stat = g.information(J, J2, Cinv, Pinv)
    # closed forms written out independently
    X = J.T @ np.linalg.solve(C, J2)
    A_want = 0.5 * (X + X.T) + Pinv
    okA = np.allclose(A, A_want, rtol=1e-10) and np.allclose(V_stat, np.linalg.inv(A_want) @ (J.T @ np.linalg.solve(C, J)) @ np.linalg.inv(A_want), rtol=1e-9)
    # V_m: models S_r(0) = S0 + L z, covariance L L'
    L = rng.standard_normal((ns, ns)) * 0.02
    Sig = L @ L.T
    B = Ainv @ J.T @ Cinv
    V_m_true = B @ Sig @ B.T
    S_models = S0 + rng.standard_normal((200, ns)) @ L.T
    V_m = g.model_covariance(S_models, J, Cinv, Ainv)
    # the same thing with numpy's covariance
    V_m_np = np.cov((B @ (S_models - S_models.mean(axis=0)).T))
    ratio = np.diag(V_m) / np.diag(V_m_true)
    ok_vm = bool(np.all((ratio > 0.67) & (ratio < 1.41))) and np.allclose(V_m, V_m_np, rtol=1e-10)
    record("T13 A, V_stat closed forms; V_m from 200 toy models vs. analytic", okA and ok_vm,
           "A and V_stat equal to closed forms %s; ratio of the 12 diagonal entries of V_m in [%.3f, %.3f] (limits 0.67, 1.41); "
           "equal to numpy.cov %s" % (okA, ratio.min(), ratio.max(), np.allclose(V_m, V_m_np, rtol=1e-10)))
    # V_stat and the pull: data fluctuating with C, exact linear model with J2 = J
    F, A, Ainv, V_stat = g.information(J, J, Cinv, Pinv)
    theta_star = 0.1 * rng.standard_normal(npar)
    f = lambda th: S0 + J @ th
    sigma = np.sqrt(np.diag(V_stat))
    Lc = np.linalg.cholesky(C)
    m = g.fit(f(theta_star), f, J, C, Cinv, Pinv, sigma, 1e-3, 15)
    nrep = 4000
    th = np.empty((nrep, npar))
    for i in range(nrep):
        S_obs = f(theta_star) + Lc @ rng.standard_normal(ns)
        th[i] = g.fit(S_obs, f, J, C, Cinv, Pinv, sigma, 0.1, 5)["theta"]
    pull = (th - m["theta"]) / sigma
    mean_pull = pull.mean(axis=0)
    sd_pull = pull.std(axis=0, ddof=1)
    emp = np.cov(th.T)
    rat = np.diag(emp) / np.diag(V_stat)
    ok = (np.all(np.abs(mean_pull) < 4.0 / math.sqrt(nrep)) and np.all(np.abs(sd_pull - 1.0) < 4.0 / math.sqrt(2 * nrep))
          and np.all(np.abs(m["theta"]) < np.abs(theta_star) + 1e-12 + 10 * sigma))
    record("T14 4000 linear pseudo-experiments: pull has mean 0 and width 1 against V_stat and m", ok,
           "largest |mean pull| %.3f (limit %.3f); width of the pull in [%.3f, %.3f]; diag(cov) / diag(V_stat) in [%.3f, %.3f]"
           % (float(np.abs(mean_pull).max()), 4.0 / math.sqrt(nrep), sd_pull.min(), sd_pull.max(), rat.min(), rat.max()))


def test_phi_bins():
    pi = math.pi
    phis = np.array([-pi, -pi + 1e-12, -pi + pi / 6 - 1e-9, -pi + pi / 6 + 1e-9, 0.0 - 1e-9, 0.0 + 1e-9, pi - 1e-9, pi,
                     3.1415927, -3.1415927])
    want = [0, 0, 0, 1, 5, 6, 11, 11, 11, 0]
    got = list(g.phi_bin(phis))
    record("T15 phi bins and the two ends", got == want, "got %s want %s" % (got, want))


if __name__ == "__main__":
    test_mass()
    test_layer()
    test_grid_against_cells_py()
    test_binning_by_hand()
    test_small_bin_statistics()
    test_variance_unbiased()
    test_per_entry_covariance_mc()
    test_linear_toy()
    test_quadratic_toy()
    test_vm_and_vstat()
    test_phi_bins()
    nfail = sum(1 for r in RESULTS if not r[1])
    print("\n%d tests, %d failed" % (len(RESULTS), nfail))
    with open(os.path.join(HERE, "known_answer_tests_output.txt"), "w", encoding="utf-8", newline="\n") as fh:
        for name, ok, detail in RESULTS:
            fh.write("[%s] %s : %s\n" % ("PASS" if ok else "FAIL", name, detail))
        fh.write("%d tests, %d failed\n" % (len(RESULTS), nfail))
    sys.exit(1 if nfail else 0)
