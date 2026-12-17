import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

# ---------- A. Corollary 14 / Remark 15 ----------
rng = np.random.default_rng(2024)
def rho2_post(F, S0):
    S = np.linalg.inv(F + np.linalg.inv(S0)); return np.diag(S)/np.diag(S0)
def sqrtm(S):
    w, v = np.linalg.eigh(S); return (v*np.sqrt(w))@v.T
print("A1 diagonal prior, rank-deficient F, random; identity and iff")
worst = 0; iff_ok = True
for trial in range(200):
    n = 6; r = rng.integers(1, 5)
    Aa = rng.normal(size=(n, r)); F = Aa@Aa.T
    if trial % 2 == 0:  # force some axes into the kernel
        F[[1, 4], :] = 0; F[:, [1, 4]] = 0
    S0 = np.diag(rng.uniform(0.1, 3, n))
    Sh = sqrtm(S0); Ft = Sh@F@Sh
    lam, U = np.linalg.eigh(Ft)
    lhs = rho2_post(F, S0)
    rhs = (U**2)@(1/(1+np.clip(lam, 0, None)))
    worst = max(worst, np.abs(lhs-rhs).max())
    ker_axis = np.abs(F).max(axis=0) < 1e-12
    iff_ok &= np.all(ker_axis == (np.abs(lhs-1) < 1e-9))
print("  max|rho_k^2 - sum_i u_ik^2 rho_i^2| =", worst, "; iff(axis in kerF <=> rho=1) holds in all trials:", iff_ok)

print("A2 non-diagonal prior: formula as written (weights (u_i)_k^2) vs Remark 15 weights")
worst1 = worst2 = 0
for trial in range(200):
    n = 4; Aa = rng.normal(size=(n, 2)); F = Aa@Aa.T
    B = rng.normal(size=(n, n)); S0 = B@B.T + 0.3*np.eye(n)
    Sh = sqrtm(S0); lam, U = np.linalg.eigh(Sh@F@Sh)
    lhs = rho2_post(F, S0)
    w1 = (U**2)@(1/(1+np.clip(lam, 0, None)))
    C = Sh/np.linalg.norm(Sh, axis=0)  # columns = chat_k
    w2 = ((U.T@C)**2).T@(1/(1+np.clip(lam, 0, None)))
    worst1 = max(worst1, np.abs(lhs-w1).max()); worst2 = max(worst2, np.abs(lhs-w2).max())
print("  as written:", worst1, " Remark 15 weights:", worst2)

print("A3 reviewer (c): F=diag(1,1,0), correlated prior; is e_3 in ker F => rho_3=1 ?")
S0 = np.array([[1,0,0.5],[0,1,0.5],[0.5,0.5,1.0]])
w = np.linalg.eigvalsh(S0); print("  S0 eigenvalues", w)
F = np.diag([1., 1., 0.])
print("  F e3 =", F[:, 2], " rho_3^2 =", rho2_post(F, S0)[2], " F S0 e3 =", F@S0[:, 2])
print("  -> the implication 'e_k in ker F => rho_(k)=1' is FALSE for non-diagonal prior; Cor 14 assumes diagonal.")

# ---------- B. Prop 17/18, population-level conditional means ----------
print("\nB. Prop 17/18: z-scores of conditional mean of dlnm = -(d+ pT+ - d- pT-)/(2 pT0)")
def sample(N, rng, pT0=45.0):
    z1, z2 = rng.normal(size=(2, N))
    m = rng.normal(91.2, 3.5, N)
    s = 45*(1+0.5*np.tanh((m-91.2)/5))         # common scale rising with m
    gp = rng.integers(0, 2, N); gm = rng.integers(0, 2, N)
    pTp = s*(1+0.2*gp)*np.exp(0.3*z1); pTm = s*(1+0.2*gm)*np.exp(0.3*z2)
    return m, pTp, pTm, gp, gm   # exactly exchangeable under (pTp,gp)<->(pTm,gm), m unchanged
def zscores(x, m, mask, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = mask & (m >= lo) & (m < hi)
        if s.sum() > 50:
            out.append(x[s].mean()/(x[s].std()/np.sqrt(s.sum())))
    return np.array(out)
rng = np.random.default_rng(11)
N = 4_000_000; pT0 = 45.0
m, pTp, pTm, gp, gm = sample(N, rng)
edges = np.linspace(80, 102, 12)
for name, d in [("common d=(1,1)e-3", (1e-3, 1e-3)), ("opposite d=(1,-1)e-3", (1e-3, -1e-3))]:
    dg = np.array(d)
    dlnm = -(dg[gp]*pTp - dg[gm]*pTm)/(2*pT0)
    print(" ", name)
    for lab, mask in [("class (0,0)", (gp==0)&(gm==0)), ("class (1,1)", (gp==1)&(gm==1)),
                      ("merged (0,1)+(1,0)", gp!=gm), ("ordered class (0,1)", (gp==0)&(gm==1)),
                      ("ordered class (1,0)", (gp==1)&(gm==0))]:
        z = zscores(dlnm, m, mask, edges)
        print("    %-22s chi2/nbins = %8.2f   max|z| = %7.2f  (nbins %d)" % (lab, (z**2).mean(), np.abs(z).max(), len(z)))
# Prop 18 formula check: E[dlnm|m,(0,1)] = -(d0 a - d1 b)/(2pT0), and (1,0) = +
d0, d1 = 1e-3, -1e-3
dg = np.array([d0, d1]); dlnm = -(dg[gp]*pTp - dg[gm]*pTm)/(2*pT0)
s01 = (gp==0)&(gm==1); s10 = (gp==1)&(gm==0)
sel = s01 & (m>90)&(m<92); a = pTp[sel].mean(); b = pTm[sel].mean()
print("  Prop18: E dlnm|(0,1) =", dlnm[sel].mean(), " formula", -(d0*a-d1*b)/(2*pT0))
sel = s10 & (m>90)&(m<92)
print("          E dlnm|(1,0) =", dlnm[sel].mean(), " formula", +(d0*a-d1*b)/(2*pT0), "(a,b from class (0,1))")

# reviewer's own toy (iid): sample-size scaling of the (0,0) class mean pT difference
print("\n  Reviewer toy sample: class (0,0) <pT+>-<pT-> versus N (should shrink like 1/sqrt(N))")
for N in [30000, 480000, 7_680_000]:
    r = np.random.default_rng(7)
    pp = r.gamma(2.0, 0.45, N)+0.5; pm = r.gamma(2.0, 0.45, N)+0.5
    g1 = r.integers(0, 2, N); g2 = r.integers(0, 2, N)
    s = (g1==0)&(g2==0); dif = pp[s]-pm[s]
    print("   N=%8d  diff=%+.4f  stderr=%.4f  z=%+.2f" % (N, dif.mean(), dif.std()/np.sqrt(s.sum()), dif.mean()/(dif.std()/np.sqrt(s.sum()))))

# ---------- C. Lemma 16 first-order factor ----------
print("\nC. Lemma 16: dln m_reco = -1/2 [ dr+/(1+r+) + dr-/(1+r-) ] exactly to first order in dr")
rp, rm, e = 0.3, -0.2, 1e-7
f = lambda a, b: -0.5*np.log((1+a)*(1+b))
print("  numeric d/dr+:", (f(rp+e, rm)-f(rp-e, rm))/(2*e), " note's -1/2:", -0.5, " exact -1/(2(1+r+)):", -0.5/(1+rp))

# ---------- D. Energy distance squared is an exact quadratic form in h, any dimension ----------
print("\nD. ED^2(q+h,q) = -h^T D h exactly (n=2 discrete support), h with sum 0")
r = np.random.default_rng(5); pts = r.normal(size=(40, 2)); D = np.linalg.norm(pts[:, None]-pts[None], axis=2)
q = r.dirichlet(np.ones(40)); h = r.normal(size=40); h -= h.mean(); h *= 0.3*q.min()/np.abs(h).max()
q2 = q+h
ED2 = 2*q2@D@q - q2@D@q2 - q@D@q
print("  ED^2 =", ED2, "  -h^T D h =", -h@D@h, " (positive:", ED2 > 0, ")")
# conditional negative definiteness on sum-zero vectors in 200 random trials
mn = min(-(lambda v: v@D@v)((lambda x: x-x.mean())(r.normal(size=40))) for _ in range(200)); print("  min over 200 random sum-zero v of -v^T D v =", mn)

# ---------- E. Remark (Widths): fixed sigma+^2+sigma-^2 ----------
print("\nE. Widths: V=s+^2+s-^2+2c s+ s-; move (s+,s-) at fixed s+^2+s-^2")
sp, sm = 1.0, 1.0
for c in [0.0, 0.3]:
    V = lambda a, b: a*a+b*b+2*c*a*b
    th = 0.1; a, b = np.cos(np.pi/4+th), np.sin(np.pi/4+th)
    print("  c=%.1f  V(equal split)=%.4f  V(shifted split, same sum of squares)=%.4f" % (c, V(np.cos(np.pi/4), np.sin(np.pi/4)), V(a, b)))
