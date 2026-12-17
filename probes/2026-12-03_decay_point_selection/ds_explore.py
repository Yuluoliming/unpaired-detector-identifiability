# -*- coding: utf-8 -*-
"""A first look at how the pass fraction "both muons have a global track" depends on the pair's kinematics.

Probe, data only, exploration: it reads ONLY the J/psi pairs whose event index is even (the training half).  The odd
half, the psi(2S) and the Upsilon(1S) are kept unseen for the tests of ds_pass.py.  Nothing here is a result; the
tables serve to choose the variables and the binning of the map.

Pass: both muons have a stored impact parameter inside the guards (ds_rule.py: "valid").
Variables per pair (stored directions):
    D     = phi(mu-) - phi(mu+), wrapped to (-pi, pi]      D > 0: the two muons bend away from each other
    s     = 1/pT(mu+) + 1/pT(mu-)   [1/GeV]                the two bending angles add up in the muon system
    u(A)  = D + A s                                         separation in phi at a radius where a muon has turned A/pT
    |d_eta| = |eta(mu-) - eta(mu+)|,   class = |eta| of the two muons in steps of 0.6
usage: python -B ds_explore.py > log_explore.txt
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import dc_origin as O  # noqa: E402


def load_half(parity):
    raw = O.load("charm")
    cfg = O.RES["J/psi"]
    m = raw["m"]
    keep = (m >= cfg["read"][0]) & (m < cfg["read"][1]) & (np.minimum(raw["pt1"], raw["pt2"]) >= 8.0) & (np.maximum(raw["pt1"], raw["pt2"]) >= 13.0)
    keep &= (raw["entry"] % 2 == parity)
    g = lambda k: raw[k][keep].astype(np.float64)
    pt1, pt2, e1, e2, f1, f2, q1 = g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
    r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
    pos1 = q1 > 0
    ptp, ptn = np.where(pos1, pt1, pt2), np.where(pos1, pt2, pt1)
    ep, en = np.where(pos1, e1, e2), np.where(pos1, e2, e1)
    fp, fn = np.where(pos1, f1, f2), np.where(pos1, f2, f1)
    D = (fn - fp + math.pi) % (2.0 * math.pi) - math.pi
    ok = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0) & (s1 < 10.0) & (s2 > 0) & (s2 < 10.0)
    return dict(m=g("m"), ptp=ptp, ptn=ptn, ep=ep, en=en, D=D, ok=ok)


def table(name, ok, a, ea, b, eb, fmt_a="%+.2f", fmt_b="%.3f"):
    ia, ib = np.digitize(a, ea) - 1, np.digitize(b, eb) - 1
    na, nb = len(ea) - 1, len(eb) - 1
    good = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
    n = np.bincount((ia * nb + ib)[good], minlength=na * nb).reshape(na, nb)
    p = np.bincount((ia * nb + ib)[good], weights=ok[good].astype(float), minlength=na * nb).reshape(na, nb)
    print(name)
    print("  %15s | " % "" + " ".join("%13s" % ((fmt_b + "-" + fmt_b) % (eb[j], eb[j + 1])) for j in range(nb)))
    for i in range(na):
        print("  %15s | " % ((fmt_a + "," + fmt_a) % (ea[i], ea[i + 1])) + " ".join(("%5.3f (%6d)" % (p[i, j] / n[i, j], n[i, j])) if n[i, j] >= 50 else "%13s" % "-" for j in range(nb)))


def deviance(ok, cell, ncell):
    n = np.bincount(cell, minlength=ncell).astype(float)
    p = np.bincount(cell, weights=ok.astype(float), minlength=ncell)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log(p / n), 0.0) + np.where(n - p > 0, (n - p) * np.log((n - p) / n), 0.0)
    return -2.0 * float(t.sum()), int((n > 0).sum())


def main():
    d = load_half(0)
    ok, D = d["ok"], d["D"]
    s = 1.0 / d["ptp"] + 1.0 / d["ptn"]
    de = np.abs(d["en"] - d["ep"])
    cp, cn = np.minimum((np.abs(d["ep"]) / 0.6).astype(int), 3), np.minimum((np.abs(d["en"]) / 0.6).astype(int), 3)
    print("J/psi read range, even events: %d pairs, pass fraction %.4f ; D > 0 share: all %.4f, passing %.4f" % (ok.size, ok.mean(), (D > 0).mean(), (D[ok] > 0).mean()))
    print("quantiles of s [1/GeV]: %s ; of |d_eta|: %s ; of |D|: %s" % (" ".join("%.3f" % v for v in np.quantile(s, [0.05, 0.25, 0.5, 0.75, 0.95])),
                                                                         " ".join("%.3f" % v for v in np.quantile(de, [0.05, 0.25, 0.5, 0.75, 0.95])), " ".join("%.3f" % v for v in np.quantile(np.abs(D), [0.05, 0.25, 0.5, 0.75, 0.95]))))
    print("pass fraction by the |eta| class of mu+ (rows) and mu- (columns), D < 0 | D > 0 (pairs):")
    for i in range(4):
        print("   " + " ; ".join(("%.3f | %.3f (%6d)" % (ok[(cp == i) & (cn == j) & (D < 0)].mean(), ok[(cp == i) & (cn == j) & (D > 0)].mean(), ((cp == i) & (cn == j)).sum())) if ((cp == i) & (cn == j)).sum() > 500 else "%24s" % "-" for j in range(4)))
    eD = np.array([-0.70, -0.50, -0.40, -0.34, -0.30, -0.26, -0.22, -0.18, -0.14, -0.10, -0.06, -0.02, 0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.40, 0.50, 0.70])
    es = np.array([0.0, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21])
    for name, sel in (("both |eta| < 0.6", (cp == 0) & (cn == 0)), ("both 0.6-1.2", (cp == 1) & (cn == 1)), ("both 1.2-1.8", (cp == 2) & (cn == 2)), ("both 1.8-2.4", (cp == 3) & (cn == 3))):
        table("pass fraction (pairs): D (rows) x s (columns), %s, |d_eta| < 0.15" % name, ok[sel & (de < 0.15)], D[sel & (de < 0.15)], eD, s[sel & (de < 0.15)], es)
    sel = (cp <= 1) & (cn <= 1)
    table("pass fraction (pairs): D (rows) x |d_eta| (columns), both |eta| < 1.2, all s", ok[sel], D[sel], eD, de[sel], np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.80]))
    # ---- does one combination u = D + A s carry the dependence?  deviance of binned models, per |eta| class pair
    print("collapse test: deviance of a binned model in (u, |d_eta|) against one in (D, s, |d_eta|), same number of bins along the first axis")
    ede = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 5.0])
    for name, sel in (("both |eta| < 1.2", (cp <= 1) & (cn <= 1)), ("both |eta| >= 1.2", (cp >= 2) & (cn >= 2)), ("one each side of 1.2", ((cp <= 1) & (cn >= 2)) | ((cp >= 2) & (cn <= 1)))):
        o, Ds, ss, dd = ok[sel], D[sel], s[sel], de[sel]
        ie = np.digitize(dd, ede) - 1
        base, _ = deviance(o, np.zeros(o.size, int), 1)
        iD = np.clip(((Ds + 0.8) / 0.02).astype(int), 0, 79)
        isb = np.clip((ss / 0.03).astype(int), 0, 6)
        full, nfull = deviance(o, (iD * 7 + isb) * 7 + ie, 80 * 7 * 7)
        d2, n2 = deviance(o, iD * 7 + ie, 80 * 7)
        line = "  %-22s pairs %7d ; no model %.0f ; (D, |d_eta|) %.0f [%d cells] ; (D, s, |d_eta|) %.0f [%d cells] ; (u, |d_eta|) by A:" % (name, o.size, base, d2, n2, full, nfull)
        for A in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            iu = np.clip(((Ds + A * ss + 0.8) / 0.02).astype(int), 0, 119)
            dv, _ = deviance(o, iu * 7 + ie, 120 * 7)
            line += " %.1f: %.0f" % (A, dv)
        print(line)


if __name__ == "__main__":
    main()
