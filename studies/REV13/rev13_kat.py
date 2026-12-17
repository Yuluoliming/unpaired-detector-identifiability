# -*- coding: utf-8 -*-
"""REV13 known-answer tests.

Run before any real input is touched.  Every test compares the vectorised
production path with an independent path written here (a hand calculation, an
explicit scalar loop, or closed-form linear algebra).
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

sys.stdout.reconfigure(encoding="utf-8")

import math
import time

import numpy as np

import rev13_lib as L

OUT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(OUT, "known_answer_tests_output.txt")

_lines = []


def say(msg=""):
    print(msg)
    _lines.append(str(msg))


FAILS = []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    if not ok:
        FAILS.append(name)
    say("[%s] %s%s" % (tag, name, ("   " + detail) if detail else ""))


# ---------------------------------------------------------------- scalar helpers
def scalar_mass(pt1, eta1, phi1, pt2, eta2, phi2, m=L.MUON_MASS):
    x1, y1 = pt1 * math.cos(phi1), pt1 * math.sin(phi1)
    z1 = pt1 * math.sinh(eta1)
    x2, y2 = pt2 * math.cos(phi2), pt2 * math.sin(phi2)
    z2 = pt2 * math.sinh(eta2)
    e1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1 + m * m)
    e2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2 + m * m)
    dot = x1 * x2 + y1 * y2 + z1 * z2
    m2 = 2.0 * m * m + 2.0 * (e1 * e2 - dot)
    return math.sqrt(max(m2, 0.0))


def scalar_cell(pt1, eta1, pt2, eta2):
    if not (pt1 > 3.5 and pt2 > 3.5):
        return -1
    if not (abs(eta1) < 2.4 and abs(eta2) < 2.4):
        return -1
    e = 0.5 * (abs(eta1) + abs(eta2))
    p = 0.5 * (pt1 + pt2)
    if e < 0.6:
        ieta = 0
    elif e < 1.2:
        ieta = 1
    elif e < 1.8:
        ieta = 2
    elif e < 2.4:
        ieta = 3
    else:
        return -1
    if p < 3.5:
        return -1
    elif p < 5.0:
        ipt = 0
    elif p < 8.0:
        ipt = 1
    elif p < 15.0:
        ipt = 2
    elif p < 40.0:
        ipt = 3
    elif p < 200.0:
        ipt = 4
    else:
        return -1
    return ieta * 5 + ipt


def scalar_phi_bin(ph):
    k = int(math.floor((ph + math.pi) / (math.pi / 6.0)))
    return min(max(k, 0), 11)


def scalar_statistics(samp, theta, cell_list, n_classes, window, used_mask):
    """Pair-by-pair transcription of sections 3 and 6.1 (independent of rev13_lib)."""
    n = int(samp["n"])
    nbins = len(cell_list) * 12 * n_classes
    pos_of = {int(c): i for i, c in enumerate(cell_list)}
    acc = [[] for _ in range(nbins)]
    for i in range(n):
        ok = True
        cpt = [0.0, 0.0]
        for s in (0, 1):
            j = i + s * n
            pt = float(samp["pt_gen"][j])
            et = float(samp["eta_gen"][j])
            ph = float(samp["phi_gen"][j])
            qq = float(samp["q"][j])
            rr = float(samp["r"][j])
            cc = float(samp["center"][j])
            aet = abs(et)
            if aet < 1.2:
                g = 0
            elif aet < 2.4:
                g = 1
            else:
                g = -1
            if g >= 0:
                a, kap, c, s_, d, eps = (float(theta[6 * g + k]) for k in range(6))
                rp = (cc + (1.0 + kap) * (rr - cc)
                      + qq * (pt / 45.0) * (c * math.cos(ph) + s_ * math.sin(ph) + d)
                      + a - eps / pt)
            else:
                rp = rr
            if not (rr > -1.5):
                ok = False
            if not (rp > -1.0):
                ok = False
            cpt[s] = pt / (1.0 + rp)
        if not ok:
            continue
        eta1 = float(samp["eta_reco"][i])
        eta2 = float(samp["eta_reco"][i + n])
        phi1 = float(samp["phi_reco"][i])
        phi2 = float(samp["phi_reco"][i + n])
        if not (abs(eta1) < 2.4 and abs(eta2) < 2.4):
            continue
        cell = scalar_cell(cpt[0], eta1, cpt[1], eta2)
        if cell < 0 or cell not in pos_of:
            continue
        if float(samp["q"][i]) > 0:
            phi_pos, pt_pos, pt_neg = phi1, cpt[0], cpt[1]
            eta_pos, eta_neg = eta1, eta2
        else:
            phi_pos, pt_pos, pt_neg = phi2, cpt[1], cpt[0]
            eta_pos, eta_neg = eta2, eta1
        kb = scalar_phi_bin(phi_pos)
        if n_classes == 1:
            cls = 0
        else:
            # class = 2 * (group of the positive muon) + (group of the negative one)
            g_pos = 0 if abs(eta_pos) < 1.2 else 1
            g_neg = 0 if abs(eta_neg) < 1.2 else 1
            cls = 2 * g_pos + g_neg
        mass = scalar_mass(cpt[0], eta1, phi1, cpt[1], eta2, phi2)
        lo, hi = window
        if not (math.isfinite(mass) and mass >= lo and mass < hi):
            continue
        b = (pos_of[cell] * 12 + kb) * n_classes + cls
        acc[b].append((mass, 1.0 / pt_pos - 1.0 / pt_neg, float(samp["weight"][i])))

    vals = np.full((nbins, 3), np.nan)
    for b in range(nbins):
        ent = acc[b]
        if len(ent) == 0:
            continue
        sw = sum(e[2] for e in ent)
        if sw <= 0.0:
            continue
        mean = sum(e[2] * e[0] for e in ent) / sw
        q = sum(e[2] * e[1] for e in ent) / sw
        vals[b, 0] = mean
        vals[b, 2] = q
        if len(ent) > 1:
            wd = sum(e[2] * (e[0] - mean) ** 2 for e in ent) / sw
            vals[b, 1] = wd * len(ent) / (len(ent) - 1)
    return vals[used_mask].ravel()


def same_vectors(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False, float("nan"), "shape %s vs %s" % (a.shape, b.shape)
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False, float("nan"), "NaN pattern differs in %d entries" % int(np.sum(na != nb))
    fin = ~na
    if not np.any(fin):
        return True, 0.0, "all entries NaN"
    d = float(np.max(np.abs(a[fin] - b[fin])))
    scale = float(np.max(np.abs(b[fin]))) if np.any(b[fin]) else 1.0
    return d <= 1e-12 * max(1.0, scale), d, "max|diff| = %.3e" % d


def crafted_sample(n, seed):
    rng = np.random.default_rng(seed)
    q1 = np.where(rng.random(n) < 0.5, 1, -1).astype(np.int8)
    samp = {
        "n": n,
        "draws_per_pair": 1,
        "n_generator_pairs": n,
        "q": np.concatenate([q1, (-q1).astype(np.int8)]),
        "pt_gen": np.concatenate([rng.uniform(3.0, 70.0, n), rng.uniform(3.0, 70.0, n)]),
        "eta_gen": np.concatenate([rng.uniform(-2.7, 2.7, n), rng.uniform(-2.7, 2.7, n)]),
        "phi_gen": rng.uniform(-np.pi, np.pi, 2 * n),
        "r": rng.uniform(-0.35, 0.45, 2 * n),
        "weight": rng.uniform(0.4, 2.5, n),
    }
    samp["center"] = samp["r"] + rng.normal(0.0, 0.02, 2 * n)
    samp["eta_reco"] = samp["eta_gen"] + rng.normal(0.0, 0.03, 2 * n)
    samp["phi_reco"] = samp["phi_gen"] + rng.normal(0.0, 0.03, 2 * n)
    # the first muon of a pair is systematically more forward than the second one,
    # as in the kit's samples; a class numbered by file order instead of by
    # generator charge is then clearly wrong
    samp["eta_gen"][:n] = rng.uniform(-2.7, 2.7, n)
    samp["eta_gen"][n:] = rng.uniform(-1.15, 1.15, n)
    samp["eta_reco"][:n] = samp["eta_gen"][:n] + rng.normal(0.0, 0.03, n)
    samp["eta_reco"][n:] = samp["eta_gen"][n:] + rng.normal(0.0, 0.03, n)
    # a few muons with a failed kernel draw and a few with |eta_gen| >= 2.4
    samp["r"][3] = -1.6
    samp["r"][n + 5] = -1.55
    return samp


def main():
    t_all = time.time()
    say("REV13 known-answer tests")
    say("numpy %s, scipy %s" % (np.__version__, L.linalg.__name__))
    say("")

    # ---------------------------------------------------------------- T1 layer
    say("T1  the correction layer on one muon, by hand")
    pt = 45.0
    eta = 0.5
    ph = 0.3
    q = 1.0
    r = 0.02
    cen = 0.005
    th = np.zeros(12)
    th[0], th[1], th[2], th[3], th[4], th[5] = 1e-3, 0.1, 2e-3, 3e-3, 4e-3, 2e-3
    th[6], th[7], th[8], th[9], th[10], th[11] = -2e-3, -0.05, 6e-3, -7e-3, 1.5e-2, 4e-3

    hand_g0 = (cen + (1.0 + 0.1) * (r - cen)
               + 1.0 * (pt / 45.0) * (2e-3 * math.cos(ph) + 3e-3 * math.sin(ph) + 4e-3)
               + 1e-3 - 2e-3 / pt)
    got = L.corrected_residual(th, np.array([pt]), np.array([eta]), np.array([ph]),
                               np.array([q]), np.array([r]), np.array([cen]))[0]
    check("T1a bucket muon (|eta_gen| = 0.5, group g0)",
          abs(got - hand_g0) <= 1e-14 * max(1.0, abs(hand_g0)),
          "hand %.17g, code %.17g, |diff| %.3e" % (hand_g0, got, abs(got - hand_g0)))
    say("     reconstructed pT by hand = %.17g" % (pt / (1.0 + hand_g0)))

    eta1 = 1.5
    hand_g1 = (cen + (1.0 - 0.05) * (r - cen)
               + 1.0 * (pt / 45.0) * (6e-3 * math.cos(ph) - 7e-3 * math.sin(ph) + 1.5e-2)
               - 2e-3 - 4e-3 / pt)
    got1 = L.corrected_residual(th, np.array([pt]), np.array([eta1]), np.array([ph]),
                                np.array([q]), np.array([r]), np.array([cen]))[0]
    check("T1b endcap muon (|eta_gen| = 1.5, group g1)",
          abs(got1 - hand_g1) <= 1e-14 * max(1.0, abs(hand_g1)),
          "hand %.17g, code %.17g" % (hand_g1, got1))

    eta2 = 2.5
    got2 = L.corrected_residual(th, np.array([pt]), np.array([eta2]), np.array([ph]),
                                np.array([q]), np.array([r]), np.array([cen]))[0]
    check("T1c muon with |eta_gen| >= 2.4 is not corrected (r' = r)",
          got2 == r, "code %.17g, r %.17g" % (got2, r))

    got0 = L.corrected_residual(np.zeros(12), np.array([pt]), np.array([eta]), np.array([ph]),
                                np.array([q]), np.array([r]), np.array([cen]))[0]
    check("T1d theta = 0 gives back the kernel residual", got0 == r, "%.17g vs %.17g" % (got0, r))

    # --------------------------------------------------- T2 one bin by hand
    say("")
    say("T2  mean, variance and charge of one bin, by hand")
    mass = np.array([91.0, 91.5, 90.5, 92.0, 90.0])
    chg = np.array([1e-3, -2e-3, 5e-4, 0.0, 3e-3])
    w = np.ones(5)
    mean, var, qs, cnt = L.aggregate(np.zeros(5, dtype=np.int64), w, mass, chg, 1)
    hand_mean = 91.0
    hand_var = float(np.sum((mass - hand_mean) ** 2) / 4.0)
    hand_q = float(np.sum(chg) / 5.0)
    check("T2a unweighted: mean", abs(mean[0] - hand_mean) <= 1e-13, "%.15g vs %.15g" % (mean[0], hand_mean))
    check("T2b unweighted: variance with n-1 = 4", abs(var[0] - hand_var) <= 1e-13,
          "%.15g vs %.15g (np.var ddof=1 %.15g)" % (var[0], hand_var, np.var(mass, ddof=1)))
    check("T2c unweighted: charge statistic", abs(qs[0] - hand_q) <= 1e-18,
          "%.15g vs %.15g" % (qs[0], hand_q))

    m3 = np.array([90.0, 91.0, 92.0])
    c3 = np.array([1e-3, 2e-3, -3e-3])
    w3 = np.array([1.0, 2.0, 0.5])
    mean, var, qs, cnt = L.aggregate(np.zeros(3, dtype=np.int64), w3, m3, c3, 1)
    h_mean = 318.0 / 3.5
    h_var = ((1.0 * (90.0 - h_mean) ** 2 + 2.0 * (91.0 - h_mean) ** 2
              + 0.5 * (92.0 - h_mean) ** 2) / 3.5) * 3.0 / 2.0
    h_q = (1e-3 + 2e-3 * 2.0 - 3e-3 * 0.5) / 3.5
    check("T2d weighted: mean (sum w x / sum w)",
          abs(mean[0] - 90.857142857142857) <= 1e-12, "%.15g (hand %.15g)" % (mean[0], h_mean))
    check("T2e weighted: variance = weighted central moment * n/(n-1), n = 3 entries",
          abs(var[0] - 0.6122448979591837) <= 1e-12, "%.15g (hand %.15g)" % (var[0], h_var))
    check("T2f weighted: charge = 1e-3", abs(qs[0] - 1e-3) <= 1e-18, "%.15g (hand %.15g)" % (qs[0], h_q))
    check("T2g entries counted, not the sum of weights", cnt[0] == 3.0, "cnt %.15g" % cnt[0])

    # ---------------------------------------------------------- T3 linear toy
    say("")
    say("T3  linear toy: the fit must give back the injected values")
    rng = np.random.default_rng(20261128)
    nstat, npar = 24, 12
    J = rng.normal(0.0, 60.0, size=(nstat, npar))
    C = np.zeros((nstat, nstat))
    for b in range(0, nstat, 3):
        A = rng.normal(0.0, 1.0, size=(3, 3))
        C[b:b + 3, b:b + 3] = (A @ A.T + 2.0 * np.eye(3))
    S0 = rng.normal(0.0, 1.0, nstat)
    prior = np.array([2e-3, 0.15, 2e-3, 2e-3, 2e-3, 3e-3,
                      2e-3, 0.15, 8e-3, 8e-3, 2e-2, 3e-3])
    theta_star = prior * rng.uniform(0.2, 0.6, npar) * rng.choice([-1.0, 1.0], npar)
    sfun = lambda t: S0 + J @ t
    S_obs = S0 + J @ theta_star

    gn0 = L.GaussNewton(J, C, np.full(npar, np.inf))
    out0 = L.run_fit(gn0, S_obs, sfun, prior, 5, 0.1)
    rel = np.max(np.abs(out0["theta"] - theta_star) / np.maximum(np.abs(theta_star), 1e-300))
    check("T3a no prior: recovered = injected, relative difference <= 1e-8",
          rel <= 1e-8, "max relative difference %.3e" % rel)
    check("T3b no prior: |chi2| at the minimum is ~0", abs(out0["chi2"]) <= 1e-12,
          "chi2 %.3e" % out0["chi2"])
    check("T3c no prior: convergence flag and n_fits = %d (1 + 1 zero move)" % out0["n_fits"],
          out0["converged"] and out0["n_fits"] == 2, "converged %s" % out0["converged"])

    F = J.T @ np.linalg.solve(C, J)
    Pinv = np.diag(1.0 / prior ** 2)
    analytic = np.linalg.solve(F + Pinv, F @ theta_star)
    gn1 = L.GaussNewton(J, C, prior)
    out1 = L.run_fit(gn1, S_obs, sfun, prior, 5, 0.1)
    rel1 = np.max(np.abs(out1["theta"] - analytic) / np.maximum(np.abs(analytic), 1e-300))
    check("T3d with prior: shrinkage = (F+P^-1)^-1 F theta*, relative difference <= 1e-8",
          rel1 <= 1e-8, "max relative difference %.3e" % rel1)

    def Q(t):
        y = S_obs - (S0 + J @ t)
        return float(y @ np.linalg.solve(C, y) + t @ Pinv @ t)

    fn_star = float(theta_star @ F @ theta_star)
    fn_hat = float(out1["theta"] @ F @ out1["theta"])
    check("T3e with prior: the injection shrinks in the data-information norm theta^T F theta",
          fn_hat < fn_star,
          "theta_hat^T F theta_hat %.6g < theta*^T F theta* %.6g (factor %.4f)"
          % (fn_hat, fn_star, fn_hat / fn_star))
    check("T3f with prior: the penalised objective is minimal at theta_hat",
          Q(out1["theta"]) < Q(theta_star) and Q(out1["theta"]) < Q(np.zeros(npar)),
          "Q(hat) %.6g < Q(theta*) %.6g, Q(0) %.6g"
          % (Q(out1["theta"]), Q(theta_star), Q(np.zeros(npar))))
    say("     per-parameter |theta_hat/theta*| (correlations make single ratios exceed 1): %s"
        % np.array2string(np.abs(out1["theta"] / theta_star), precision=3))
    direct = (S_obs - S0 - J @ out1["theta"]) @ np.linalg.solve(C, S_obs - S0 - J @ out1["theta"])
    check("T3g chi2 = (S_obs - S(theta_hat))^T C^-1 (...), computed a second way",
          abs(out1["chi2"] - direct) <= 1e-8 * max(1.0, abs(direct)),
          "code %.12g, direct %.12g" % (out1["chi2"], direct))

    # ------------------------------------------------------------ T4 mass
    say("")
    say("T4  di-muon mass")
    ptb, etab = 45.0, 0.0
    m_bb = L.pair_mass(np.array([ptb]), np.array([etab]), np.array([0.0]),
                       np.array([ptb]), np.array([etab]), np.array([math.pi]))[0]
    check("T4a back-to-back muons at eta = 0: m = 2 sqrt(pT^2 + m_mu^2)",
          abs(m_bb - 2.0 * math.sqrt(ptb ** 2 + L.MUON_MASS ** 2)) <= 1e-12,
          "%.15g vs %.15g" % (m_bb, 2.0 * math.sqrt(ptb ** 2 + L.MUON_MASS ** 2)))
    p1 = (12.3, -0.77, 2.1)
    p2 = (7.4, 1.33, -0.4)
    hand = scalar_mass(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
    got = L.pair_mass(np.array([p1[0]]), np.array([p1[1]]), np.array([p1[2]]),
                      np.array([p2[0]]), np.array([p2[1]]), np.array([p2[2]]))[0]
    check("T4b explicit four-vector components", abs(got - hand) <= 1e-13, "%.15g vs %.15g" % (got, hand))

    # -------------------------------------------------------------- T5 phi bin
    say("")
    say("T5  phi bins [%s]" % ", ".join("%.2f" % (-math.pi + k * math.pi / 6.0) for k in range(13)))
    cases = [(-math.pi - 0.1, 0), (-math.pi, 0), (-math.pi + 1e-9, 0),
             (-math.pi + math.pi / 6.0 - 1e-9, 0), (-math.pi + math.pi / 6.0 + 1e-9, 1),
             (0.0, 6), (math.pi - 1e-9, 11),
             (math.pi, 11), (math.pi + 0.1, 11), (-3.9, 0)]
    ok = True
    det = []
    for val, want in cases:
        got = int(L.phi_index(np.array([val]))[0])
        det.append("%+.6f->%d" % (val, got))
        ok = ok and got == want
    check("T5a edges (-1e-9 / +1e-9 off each edge) and out-of-range values", ok, ", ".join(det))
    ok = True
    det = []
    for k in range(12):
        edge = -math.pi + k * math.pi / 6.0
        lo_side = int(L.phi_index(np.array([edge - 1e-9]))[0])
        hi_side = int(L.phi_index(np.array([edge + 1e-9]))[0])
        det.append("edge%d: %d/%d" % (k, lo_side, hi_side))
        ok = ok and lo_side == max(k - 1, 0) and hi_side == k
    check("T5b every one of the 12 edges is half-open [lo, hi)", ok, ", ".join(det))
    exact = int(L.phi_index(np.array([-math.pi + math.pi / 6.0]))[0])
    scalar = scalar_phi_bin(-math.pi + math.pi / 6.0)
    check("T5c scalar and vectorised phi bin agree where the arithmetic is exact",
          all(int(L.phi_index(np.array([-math.pi + (k + 0.5) * math.pi / 6.0]))[0]) == k
              for k in range(12)) and scalar == exact,
          "value exactly at the computed edge -pi+pi/6 lands in bin %d, not 1: (phi+pi)/(pi/6) "
          "evaluates to %.17g, one ulp below 1.  Both paths agree; the half-open rule itself is "
          "exact, this is a 1-ulp effect on a measure-zero set." % (exact, (-math.pi + math.pi / 6.0 + math.pi) / (math.pi / 6.0)))

    # ------------------------------------------------------------- T6 grid
    say("")
    say("T6  anchor cell of the pair (hand cases)")
    gcases = [
        ((10.0, 0.3, 10.0, 0.3), 0 * 5 + 2, "mean pT 10 in [8,15), mean |eta| 0.3 in [0,0.6)"),
        ((5.0, 0.3, 5.0, 0.3), 0 * 5 + 1, "mean pT exactly 5.0 -> [5,8)"),
        ((3.5, 0.3, 3.5, 0.3), -1, "muon pT exactly 3.5 is not > 3.5 -> outside"),
        ((15.0, 0.9, 15.0, 0.9), 1 * 5 + 3, "mean |eta| exactly 0.6 -> [0.6,1.2)"),
        ((45.0, 2.3, 45.0, 2.3), 3 * 5 + 4, "mean |eta| 2.3, pT 45 -> last eta and pT bin"),
        ((250.0, 0.3, 250.0, 0.3), -1, "mean pT 250 >= 200 -> outside"),
        ((10.0, 2.5, 10.0, 0.3), -1, "muon |eta| 2.5 -> outside"),
    ]
    ok = True
    det = []
    for (a, want, why) in gcases:
        got = int(L.cells_module().assign(np.array([a[0]]), np.array([a[1]]),
                                          np.array([a[2]]), np.array([a[3]]))["cell"][0])
        ok = ok and got == want
        det.append("%s: %d (want %d)" % (why, got, want))
    check("T6a cells.assign", ok, "; ".join(det))
    ok = True
    for (a, want, why) in gcases:
        got = scalar_cell(*a)
        ok = ok and got == want
    check("T6b independent scalar cell rule agrees on the same cases", ok)

    # ------------------------------------- T7 full path vs pair-by-pair loop
    say("")
    say("T7  full path against a pair-by-pair transcription (sections 3 and 6.1)")
    samp = crafted_sample(240, 7717)
    th = np.array([3e-4, 0.02, 1e-3, -2e-3, 5e-4, 1e-3,
                   5e-4, -0.03, 3e-3, 2e-3, 9e-3, -1.5e-3])
    wide = (-1.0e6, 1.0e6)
    usedJ = np.ones(len(L.J_CELLS) * 12 * L.J_CLASSES, dtype=bool)
    usedZ = np.ones(len(L.Z_CELLS) * 12 * L.Z_CLASSES, dtype=bool)
    usedJ2 = (np.arange(144) % 3 == 0)
    usedZ2 = (np.arange(288) % 4 == 1)

    for tag, cells, ncls, used, wnd in (
            ("J/psi, 12 cells, 1 class, wide window", L.J_CELLS, L.J_CLASSES, usedJ, wide),
            ("Z, 6 cells, 4 classes, wide window", L.Z_CELLS, L.Z_CLASSES, usedZ, wide),
            ("Z, subset of used bins", L.Z_CELLS, L.Z_CLASSES, usedZ2, wide),
            ("J/psi, mass window 2.95-3.25 GeV (mostly empty)", L.J_CELLS, L.J_CLASSES,
             usedJ, L.MASS_WINDOW["J"]),
            ("J/psi, mass window 0-6 GeV (populated)", L.J_CELLS, L.J_CLASSES, usedJ, (0.0, 6.0)),
    ):
        vec, info = L.resonance_statistics(samp, th, cells, ncls, wnd, used, return_info=True)
        ref = scalar_statistics(samp, th, cells, ncls, wnd, used)
        ok, dm, det = same_vectors(vec, ref)
        check("T7 %s" % tag, ok, "%s; %d statistics, %d pairs used" % (det, vec.size, info["n_pairs_used"]))
    check("T7e the crafted sample really has all muon groups and both charges",
          len(np.unique(L.group_of(samp["eta_gen"]))) == 3 and np.any(samp["q"] > 0),
          "groups %s" % np.unique(L.group_of(samp["eta_gen"])))
    n_ = samp["n"]
    e1 = samp["eta_reco"][:n_]
    e2 = samp["eta_reco"][n_:]
    fp = samp["q"][:n_] > 0
    cls_charge = (2 * (np.abs(np.where(fp, e1, e2)) < 1.2).astype(np.int64)
                  + (np.abs(np.where(fp, e2, e1)) < 1.2).astype(np.int64))
    cls_order = (2 * (np.abs(e1) < 1.2).astype(np.int64) + (np.abs(e2) < 1.2).astype(np.int64))
    check("T7f the crafted sample tells a class numbered by charge apart from one numbered by file order",
          not np.array_equal(cls_charge, cls_order),
          "by charge %s, by file order %s"
          % (np.bincount(cls_charge, minlength=4), np.bincount(cls_order, minlength=4)))

    # ------------------------------------------- T8 window edges
    say("")
    say("T8  mass window: lower edge included, upper edge excluded")
    wnd = (2.95, 3.25)
    mtest = np.array([2.95 - 1e-12, 2.95, 3.0, 3.25 - 1e-12, 3.25, np.nan])
    got = L.in_window(mtest, wnd)
    check("T8a window predicate", list(got) == [False, True, True, True, False, False],
          "mask %s" % list(got))

    # ------------------------------------------- T9 weighted variance check
    say("")
    say("T9  weighted bin against numpy on the collected entries")
    rng = np.random.default_rng(5)
    x = rng.normal(91.0, 1.5, 400)
    ww = rng.uniform(0.2, 3.0, 400)
    mean, var, qs, cnt = L.aggregate(np.zeros(400, dtype=np.int64), ww, x, x * 0.0, 1)
    hm = np.average(x, weights=ww)
    hv = np.average((x - hm) ** 2, weights=ww) * 400.0 / 399.0
    check("T9a weighted mean", abs(mean[0] - hm) <= 1e-12, "%.15g vs %.15g" % (mean[0], hm))
    check("T9b weighted variance times n/(n-1)", abs(var[0] - hv) <= 1e-12, "%.15g vs %.15g" % (var[0], hv))

    # -------------------------------------------------------------- summary
    say("")
    dt = time.time() - t_all
    say("tests: %d failed" % len(FAILS))
    if FAILS:
        say("failed: %s" % ", ".join(FAILS))
    say("total time %.1f s" % dt)
    with open(LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
    say("written %s" % LOG)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
