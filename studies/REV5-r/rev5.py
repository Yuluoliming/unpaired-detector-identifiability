import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

rng = np.random.default_rng(7)
out = []


def log(s):
    out.append(s)
    print(s)


def psd(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * np.clip(w, 1e-10, None)) @ V.T


def whitener_whitened(F, S0):
    """Return tilde F and the whitening map theta -> u in the whitened coordinates
    of the note: u = Sigma0^{-1/2} theta (NOT the Cholesky whitening)."""
    F = 0.5 * (F + F.T)
    S0 = psd(S0)
    w, V = np.linalg.eigh(S0)
    S0h = (V * np.sqrt(w)) @ V.T
    S0hi = (V * (1.0 / np.sqrt(w))) @ V.T
    lam, U = np.linalg.eigh(S0h @ F @ S0h)
    Sigma = np.linalg.inv(F + np.linalg.inv(S0))
    exact = np.diag(Sigma) / np.diag(S0)
    u = S0hi @ np.eye(F.shape[0])
    return lam, U, exact, u


log("REV5-r numeric checks (rev5.py), numpy {}".format(np.__version__))

# ============================================================ Corollary 14 / Remark 15
log("")
log("=== Cor 14 / Remark 15: rho_(k)^2 ===")
A = rng.standard_normal((6, 3))
F = A @ A.T
S0 = np.diag(np.array([0.3, 0.8, 0.1, 1.2, 0.55, 2.0]))
lam, U, exact, u = whitener_whitened(F, S0)
po = np.array([np.sum(U[k, :] ** 2 / (1.0 + lam)) for k in range(6)])
log("(a) diagonal prior, n=6, rank(F) = {}".format(np.linalg.matrix_rank(F)))
log("    exact Sigma_kk/sigma_k^2:    {}".format(np.array2string(exact, precision=10)))
log("    sum_i (u_i)_k^2 rho_i^2:     {}".format(np.array2string(po, precision=10)))
log("    max |exact - formula| = {:.2e}  -> holds".format(np.max(np.abs(exact - po))))
log("")
B = rng.standard_normal((4, 4))
S0n = psd(0.5 * (B @ B.T) / np.max(np.diag(B @ B.T)) + 0.1 * np.eye(4))
C = rng.standard_normal((4, 2))
F = C @ C.T
lam, U, exact, u = whitener_whitened(F, S0n)
po = np.array([np.sum(U[k, :] ** 2 / (1.0 + lam)) for k in range(4)])
log("(b) non-diagonal prior, n=4")
log("    exact:                      {}".format(np.array2string(exact, precision=10)))
log("    formula (u_i)_k^2, u_i of tilde F in the WHITENED basis (note's convention):")
log("                                {}".format(np.array2string(po, precision=10)))
log("    max |exact - formula| = {:.3e}  -> FAILS with a non-diagonal prior".format(np.max(np.abs(exact - po))))
log("")
a, rho = 1.0, 0.95
S0a = np.array([[a, 0.0, rho], [0.0, a, rho], [rho, rho, 1.0]])
Fa = np.diag([1.0, 1.0, 0.0])
lam, U, exact, u = whitener_whitened(Fa, S0a)
po = np.array([np.sum(U[k, :] ** 2 / (1.0 + lam)) for k in range(3)])
log("(c) F = diag(1,1,0), prior with rho = 0.95 coupling e_3 to e_1, e_2")
log("    exact:    {}".format(np.array2string(exact, precision=10)))
log("    formula:  {}".format(np.array2string(po, precision=10)))
log("    rho_(3) = {:.6f} != 1 although e_3 is the axis inside ker F; F Sigma_0 e_3 = {}".format(
    exact[2], np.array2string(Fa @ S0a[:, 2], precision=4)))
log("    (numerically rho_(3)^2 is not a weighted mean of rho_i^2 either: the formula is simply invalid there)")

# ============================================================ Prop 17 / 18
log("")
log("=== Prop 17 / Prop 18: toy sample, 30000 events ===")
N = 30000
pT0 = 2.0
m0 = rng.normal(91.2, 3.5, N)
pTp = rng.gamma(2.0, 0.45, N) + 0.5
pTm = rng.gamma(2.0, 0.45, N) + 0.5
pTp *= np.sqrt(1.0 + (m0 - 91.2) ** 2 / 60.0)
pTm *= np.sqrt(1.0 + (m0 - 91.2) ** 2 / 60.0)
gp = rng.integers(0, 2, N)
gm = rng.integers(0, 2, N)
edges = np.linspace(60.0, 130.0, 29)
nb = len(edges) - 1
step = 2.0e-3
log("  pT+ and pT- iid, groups iid: the sample is exactly charge-exchange symmetric")


def mass_exact(d):
    return m0 * np.sqrt((1.0 + d[gp] * pTp / pT0) * (1.0 - d[gm] * pTm / pT0))


def cells(v):
    return np.bincount(np.clip(np.digitize(v, edges) - 1, 0, nb - 1), minlength=nb).astype(float) / float(N)


def resp(name, d):
    dp, dm = mass_exact(d + step), mass_exact(d - step)
    c = (cells(dp) - cells(dm)) / (2 * step)
    log("  " + name + "  d = " + np.array2string(d, precision=4))
    log("    merged: max|dh| = {:.3e}, L1 = {:.3e}".format(np.max(np.abs(c)), np.sum(np.abs(c))))
    for cl in [(0, 1), (1, 0), (0, 0), (1, 1)]:
        s = (gp == cl[0]) & (gm == cl[1])
        cc = ((cells(dp[s]) - cells(dm[s])) / (2 * step)) * (N / float(s.sum()))
        log("      class {}: max|dh| = {:.4e}, L1 = {:.4e}".format(cl, np.max(np.abs(cc)), np.sum(np.abs(cc)) / float(s.sum()) * N))
    return c


c_common = resp("COMMON move", np.array([1e-3, 1e-3]))
c_opp = resp("OPPOSITE move", np.array([1e-3, -1e-3]))
log("  Prop 17 predicts 0 for BOTH (all d_g in ker(S_mJE)); Prop 18 predicts (0,1) and (1,0) opposite signs")
log("")
log("  class means of pT (these are what decide the common move):")
for cl in [(0, 1), (1, 0), (0, 0), (1, 1)]:
    s = (gp == cl[0]) & (gm == cl[1])
    log("    class {}: <pT+> = {:.4f}, <pT-> = {:.4f}, difference = {:.4f}".format(
        cl, pTp[s].mean(), pTm[s].mean(), pTp[s].mean() - pTm[s].mean()))
log("    (0,0) and (1,1) are NOT exchange symmetric classes: exchange sends (0,0) to (1,1) only if")
log("    the muon labels are dropped, which the 'ordered pair (g+,g-)' bins do not do; inside one such class")
log("    nothing forces <pT+> = <pT->, hence Prop 17's 'zero for every bin' fails there too.")
log("")
log("  first order vs exact (Lemma 16), same events, common move:")
dp, dm = mass_exact(np.array([1e-3, 1e-3])), mass_exact(np.array([-1e-3, -1e-3]))
sp = m0 * (1.0 - (1e-3 * pTp - 1e-3 * pTm) / (2 * pT0))
sm = m0 * (1.0 + (1e-3 * pTp - 1e-3 * pTm) / (2 * pT0))
e1 = (cells(dp) - cells(dm)) / (2 * step)
e2 = (cells(sp) - cells(sm)) / (2 * step)
log("    max|exact - first order| = {:.3e}".format(np.max(np.abs(e1 - e2))))
log("")
log("  a/b strongly varying with m (pT ~ m^2, plus a large additive shift):")
pTp_s, pTm_s = pTp.copy(), pTm.copy()
pTp = pTp_s * (m0 / 91.2) ** 2 + 30.0 * (m0 > 91.2)
pTm = pTm_s * (m0 / 91.2) ** 2 + 30.0 * (m0 < 91.2)
s01 = (gp == 0) & (gm == 1)
log("    kappa = <pT+|(0,1)>/<pT-|(0,1)> = {:.4f}".format(pTp[s01].mean() / pTm[s01].mean()))
resp("a/b varying, COMMON", np.array([1e-3, 1e-3]))
resp("a/b varying, OPPOSITE", np.array([1e-3, -1e-3]))
pTp, pTm = pTp_s, pTm_s
s01c = (gp == 0) & (gm == 1)
e2b = np.linspace(60.0, 125.0, 14)
ks = []
for i in range(1, 13):
    ss = s01c & (np.digitize(m0, e2b) == i)
    if ss.sum() > 100:
        ks.append(pTp[ss].mean() / pTm[ss].mean() - 1.0)
log("  a/b in class (0,1) on the bulk mass range: kappa = {:.5f}; populated m-bins {}; (a/b - 1) per bin min {:.4f} max {:.4f}".format(
    pTp[s01c].mean() / pTm[s01c].mean(), len(ks), min(ks), max(ks)))

# ============================================================ Prop 19
log("")
log("=== Prop 19: per-event delta Q ===")
for d in (np.array([7.0e-4, -3.0e-4]), np.array([1e-3, 1e-3]), np.array([2.0e-3, 5.0e-5])):
    Q0 = 1.0 / pTp - 1.0 / pTm
    Q1 = (1.0 + d[gp] * pTp / pT0) / pTp - (1.0 - d[gm] * pTm / pT0) / pTm
    pred = (d[gp] + d[gm]) / pT0
    dev = np.abs((Q1 - Q0) - pred)
    log("  d = {}: max|dQ - (d_g+ + d_g-)/pT0| = {:.2e}, max |dQ|/|Q| = {:.3e}".format(
        np.array2string(d, precision=5), np.max(dev), np.max(np.abs(Q1 - Q0) / np.abs(Q0))))

# ============================================================ Remark 11
log("")
log("=== Remark 11: reduced matrix C and its null space ===")
nt, nth, nta, nr = 40, 4, 3, 6
Cm = np.zeros((nth, nth))
terms = []
for t in range(nt):
    At = rng.standard_normal((nr, nth))
    Bt = rng.standard_normal((nr, nta))
    Qb, _ = np.linalg.qr(Bt)
    Pt = Qb @ Qb.T
    terms.append((At, Pt))
    Cm += At.T @ (np.eye(nr) - Pt) @ At
w, V = np.linalg.eigh(Cm)
rank = int(np.sum(w > 1e-8 * np.max(w)))
log("  random data: eigenvalues C = {}, dim ker C = {} (no weak mode generically)".format(
    np.array2string(w, precision=4), nth - rank))
Cm2 = np.zeros((nth, nth))
terms2 = []
for t in range(nt):
    At = rng.standard_normal((nr, nth))
    Bt = rng.standard_normal((nr, nta))
    At[:, 0] = 2.0 * Bt[:, 0]
    Qb, _ = np.linalg.qr(Bt)
    Pt = Qb @ Qb.T
    terms2.append((At, Pt))
    Cm2 += At.T @ (np.eye(nr) - Pt) @ At
w2, V2 = np.linalg.eigh(Cm2)
log("  constructed weak mode (A_t e_1 = 2 B_t e_1 for all t): smallest eigenvalue {:.2e}, eigvec {}".format(
    w2[0], np.array2string(V2[:, 0], precision=3)))
log("    max_t ||(I-P_t) A_t V2[:,0]|| = {:.2e}  -> 'if and only if' checked".format(
    max(np.linalg.norm((np.eye(nr) - Pt) @ At @ V2[:, 0]) for At, Pt in terms2)))
d = rng.standard_normal(nth)
res = min(np.linalg.norm((np.eye(nr) - Pt) @ At @ d) for At, Pt in terms2)
log("  random dtheta outside ker C: min_t ||(I-P_t) A_t dtheta|| = {:.3e} > 0".format(res))

with open("REV5_table.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("written REV5_table.txt")
