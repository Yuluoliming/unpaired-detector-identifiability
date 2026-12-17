# -*- coding: utf-8 -*-
import sys, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.optimize import root
import rev14 as R

ok_all = True
def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info)

rng = np.random.default_rng(20261128)
# ---------- Test 1: linear toy ----------
ns, npar = 40, 12
J = rng.normal(size=(ns, npar))
A_ = rng.normal(size=(ns, ns)); C = A_ @ A_.T / ns + np.eye(ns)
S0 = rng.normal(size=ns)
th_star = rng.normal(size=npar) * 0.3
Sobs = S0 + J @ th_star
Sf = lambda th: S0 + J @ th
big = np.full(npar, 1e6)
tol = np.full(npar, 1e-3)
th, nf, chi2, conv, th1, _, _ = R.fit(Sobs, Sf, J, C, big, tol, 5)
check("T1a linear, prior ~ flat: recovered = injected (rel 1e-8)",
      np.max(np.abs(th - th_star)) / np.max(np.abs(th_star)) < 1e-8, "maxrel=%.2e nfits=%d chi2=%.2e" % (np.max(np.abs(th - th_star)) / np.max(np.abs(th_star)), nf, chi2))
psig = np.full(npar, 0.5)
th, nf, chi2, conv, th1, _, _ = R.fit(Sobs, Sf, J, C, psig, tol, 5)
Ci = np.linalg.inv(C); Pi = np.diag(1 / psig ** 2)
theory = np.linalg.solve(J.T @ Ci @ J + Pi, J.T @ Ci @ J @ th_star)
sh_fit = th_star - th; sh_th = th_star - theory
check("T1b linear + prior: shrinkage equals theory (rel 1e-8)",
      np.max(np.abs(sh_fit - sh_th)) / np.max(np.abs(sh_th)) < 1e-8, "maxrel=%.2e nfits=%d (converged after 2 expected)" % (np.max(np.abs(sh_fit - sh_th)) / np.max(np.abs(sh_th)), nf))
# chi2 by hand for the linear + prior case
res = Sobs - (S0 + J @ theory)
check("T1c chi2 = residual^T C^-1 residual for the linear toy", abs(chi2 - res @ Ci @ res) < 1e-9 * max(1, abs(chi2)), "%.6f vs %.6f" % (chi2, res @ Ci @ res))

# ---------- Test 1d: quadratic toy ----------
Qd = rng.normal(size=(ns, npar, npar)) * 0.03
def Sq(th): return S0 + J @ th + np.einsum("sij,i,j->s", Qd, th, th)
Sobsq = Sq(th_star)
psig2 = np.full(npar, 1.0)
# own stop rule
th, nf, chi2, conv, th1, _, _ = R.fit(Sobsq, Sq, J, C, psig2, np.full(npar, 1e-3), 5)
check("T1d quadratic: fit stops within 5 fits by own rule", conv and nf <= 5, "nfits=%d" % nf)
# iterate to 1e-8 (<=200)
Pi2 = np.diag(1 / psig2 ** 2); H = J.T @ Ci @ J + Pi2; Hi = np.linalg.inv(H)
t = Hi @ (J.T @ Ci @ (Sobsq - Sq(np.zeros(npar)))); k = 1
while k < 200:
    st = Hi @ (J.T @ Ci @ (Sobsq - Sq(t)) - Pi2 @ t); t = t + st; k += 1
    if np.all(np.abs(st) < 1e-8): break
sol = root(lambda x: J.T @ Ci @ (Sobsq - Sq(x)) - Pi2 @ x, t, tol=1e-12)
check("T1e quadratic: iteration fixed point = root of independent solver (<1e-6 of the error scale)",
      np.max(np.abs(t - sol.x)) < 1e-6 * 0.1, "maxdiff=%.2e iterations=%d root_success=%s" % (np.max(np.abs(t - sol.x)), k, sol.success))

# ---------- Test 3: layer on single muons by hand ----------
th12 = np.zeros(12)
th12[:6] = [0.001, 0.1, 0.002, -0.001, 0.0005, 0.003]
th12[6:] = [-0.002, -0.2, 0.004, 0.003, 0.01, 0.002]
q = np.array([1.0, -1.0, 1.0]); pt = np.array([30.0, 20.0, 30.0]); eta = np.array([0.5, -2.0, 2.6]); phi = np.array([1.0, -2.0, 1.0])
r = np.array([0.01, 0.03, 0.01]); cen = np.array([0.002, 0.004, 0.002])
rp = R.apply_layer(q, pt, eta, phi, r, cen, th12)
# muon 1 (hand): 0.002 + 1.1*0.008 + (30/45)*(0.002cos1 -0.001 sin1 + 0.0005) + 0.001 - 0.003/30
h1 = 0.002 + 1.1 * 0.008 + (30 / 45) * (0.002 * math.cos(1.0) - 0.001 * math.sin(1.0) + 0.0005) + 0.001 - 0.003 / 30
check("T3a muon g0 by hand = 0.01219276", abs(rp[0] - h1) < 1e-15 and abs(rp[0] - 0.01219276) < 2e-8, "%.10f hand=%.10f" % (rp[0], h1))
# muon 2: g1, q=-1, pt 20, eta -2, phi -2
h2 = 0.004 + 0.8 * 0.026 + (-1) * (20 / 45) * (0.004 * math.cos(-2.0) + 0.003 * math.sin(-2.0) + 0.01) + (-0.002) - 0.002 / 20
check("T3b muon g1 (|eta|=2, negative charge) by hand", abs(rp[1] - h2) < 1e-15, "%.10f hand=%.10f" % (rp[1], h2))
check("T3c muon with |eta|>=2.4 left alone (r' = r)", rp[2] == r[2])
rp0 = R.apply_layer(q, pt, eta, phi, r, cen, np.zeros(12))
check("T3d theta=0: r' = r", np.allclose(rp0, r, atol=1e-18, rtol=0))

# ---------- Test 2: a bin whose mean, variance, Q are known by hand ----------
def hand_mass(pt1, pt2):  # back to back at eta=0
    E1 = math.sqrt(pt1 ** 2 + R.MMU ** 2); E2 = math.sqrt(pt2 ** 2 + R.MMU ** 2)
    return math.sqrt(2 * R.MMU ** 2 + 2 * (E1 * E2 + pt1 * pt2))
pairs = [(44.0, 46.0), (45.0, 45.0), (46.0, 43.5)]   # (pt of mu+, pt of mu-)
wts = [1.0, 2.0, 3.0]
def make(pairs, wts, phi_pos=0.1):
    n = len(pairs)
    q = np.concatenate([np.ones(n), -np.ones(n)]).astype(np.int8)
    pt = np.array([p[0] for p in pairs] + [p[1] for p in pairs])
    eta = np.zeros(2 * n)
    phi = np.concatenate([np.full(n, phi_pos), np.full(n, phi_pos + math.pi - 2 * math.pi * (phi_pos + math.pi > math.pi))])
    s = dict(q=q, pt_gen=pt, eta_gen=eta, phi_gen=phi, r=np.zeros(2 * n), center=np.zeros(2 * n),
             eta_reco=eta.copy(), phi_reco=phi, weight=np.array(wts), n=n)
    return s
for label, ww in (("unweighted", [1.0, 1.0, 1.0]), ("weighted", wts)):
    s = make(pairs, ww)
    st = R.bin_stats(s, np.zeros(12), "Z")
    ms = [hand_mass(*p) for p in pairs]
    Qs = [1 / p[0] - 1 / p[1] for p in pairs]
    W = sum(ww); mean = sum(w * m for w, m in zip(ww, ms)) / W
    v = sum(w * (m - mean) ** 2 for w, m in zip(ww, ms)) / W * 3 / 2
    Qm = sum(w * x for w, x in zip(ww, Qs)) / W
    # bin: cell 4 (ieta 0, ipt 4) -> position 0 ; phi bin of mu+ (0.1) = floor((0.1+pi)/(pi/6)) = 6 ; class 0
    b = (0 * 12 + 6) * 4 + 0
    check("T2 %s: count in bin %d is 3 and nothing elsewhere" % (label, b), st["n"][b] == 3 and st["n"].sum() == 3)
    check("T2 %s: mean mass by hand (1e-12)" % label, abs(st["mean"][b] - mean) < 1e-12, "%.12f vs %.12f" % (st["mean"][b], mean))
    check("T2 %s: variance (n-1, entries) by hand (1e-10)" % label, abs(st["var"][b] - v) < 1e-10, "%.12f vs %.12f" % (st["var"][b], v))
    check("T2 %s: charge statistic by hand (1e-14)" % label, abs(st["Q"][b] - Qm) < 1e-14, "%.14f vs %.14f" % (st["Q"][b], Qm))
# failed draw / invalid corrected residual drop the pair
s = make(pairs, [1, 1, 1]); s["r"][1] = -1.6
st = R.bin_stats(s, np.zeros(12), "Z"); check("T2c pair with r <= -1.5 is dropped (count 2)", st["n"].sum() == 2)
s = make(pairs, [1, 1, 1]); s["r"][0] = -1.2
st = R.bin_stats(s, np.zeros(12), "Z"); check("T2d pair with corrected residual <= -1 is dropped (count 2)", st["n"].sum() == 2)
# class/cell indexing: both pt 35.2, mu- at |eta|=1.5 (reco and gen), mu+ at eta 0, opposite in phi
s = make([(35.2, 35.2)], [1.0]); s["eta_reco"][1] = 1.5; s["eta_gen"][1] = 1.5
m_hand = math.sqrt(2 * R.MMU ** 2 + 2 * (math.sqrt(35.2 ** 2 + R.MMU ** 2) * math.sqrt((35.2 * math.sinh(1.5)) ** 2 + 35.2 ** 2 + R.MMU ** 2) + 35.2 * 35.2))
st = R.bin_stats(s, np.zeros(12), "Z")
nz = np.nonzero(st["n"])[0]
# mean|eta| = 0.75 -> ieta 1; mean pt 35.2 -> ipt 3; cell 1*5+3 = 8 -> position 1 in the Z list; mu+ at |eta| 0 (g0), mu- at 1.5 (g1) -> class 1; phi bin 6
bexp = (1 * 12 + 6) * 4 + 1
check("T2e class/cell indexing: bin index = %d, mass by hand %.6f" % (bexp, m_hand), list(nz) == [bexp] and abs(st["mean"][bexp] - m_hand) < 1e-10, "nonzero=%s mean=%.8f" % (nz, st["mean"][nz[0]] if len(nz) else float("nan")))
# same with the charges swapped: mu+ is the forward one -> class 2
s2 = make([(35.2, 35.2)], [1.0]); s2["eta_reco"][0] = 1.5; s2["eta_gen"][0] = 1.5
st = R.bin_stats(s2, np.zeros(12), "Z"); nz = np.nonzero(st["n"])[0]
check("T2f class with forward mu+ : class 2, bin %d" % ((1 * 12 + 6) * 4 + 2), list(nz) == [(1 * 12 + 6) * 4 + 2], "nonzero=%s" % nz)
# J/psi: pt 5, delta phi 0.65 -> cell 1 (position 0), 1 class, window
sJ = make([(5.0, 5.0)], [1.0]); sJ["phi_reco"][1] = sJ["phi_reco"][0] + 0.65
E = math.sqrt(25 + R.MMU ** 2)
mJ = math.sqrt(2 * R.MMU ** 2 + 2 * (E * E - 25 * math.cos(0.65)))
st = R.bin_stats(sJ, np.zeros(12), "J"); nz = np.nonzero(st["n"])[0]
pbin = int(math.floor((0.1 + math.pi) / (math.pi / 6)))
check("T2g J/psi pair: bin %d, mass by hand %.6f" % (pbin, mJ), list(nz) == [pbin] and abs(st["mean"][pbin] - mJ) < 1e-10 and np.isnan(st["var"][pbin]), "nonzero=%s mean=%.8f var=%s (one entry -> nan)" % (nz, st["mean"][nz[0]] if len(nz) else float("nan"), st["var"][pbin] if len(nz) else None))
print("ALL PASS" if ok_all else "SOME FAIL")
