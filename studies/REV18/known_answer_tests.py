import sys, time
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *

rng = np.random.default_rng(12345)
res = []


def report(name, expected, got, ok):
    s = "%s | expected: %s | got: %s | %s" % (name, expected, got, "PASS" if ok else "FAIL")
    print(s)
    res.append(ok)


# ---------- test 1a: angles round trip with an independent (matrix) boost ----------
n = 200000
M = 91.0
pt = rng.uniform(0, 80, n)
y = rng.uniform(-2.5, 2.5, n)
ph0 = rng.uniform(-np.pi, np.pi, n)
ct_true = rng.uniform(-1, 1, n)
phi_true = rng.uniform(-np.pi, np.pi, n)
mT = np.sqrt(M * M + pt * pt)
P4 = np.stack([mT * np.cosh(y), pt * np.cos(ph0), pt * np.sin(ph0), mT * np.sinh(y)], 1)
beta = P4[:, 1:] / P4[:, :1]
b2 = (beta ** 2).sum(1)
g = 1 / np.sqrt(1 - b2)
L = np.zeros((n, 4, 4))   # lab -> rest
L[:, 0, 0] = g
L[:, 0, 1:] = -g[:, None] * beta
L[:, 1:, 0] = -g[:, None] * beta
L[:, 1:, 1:] = np.eye(3)[None] + ((g - 1) / b2)[:, None, None] * beta[:, :, None] * beta[:, None, :]
Linv = np.zeros_like(L)   # rest -> lab
Linv[:, 0, 0] = g
Linv[:, 0, 1:] = g[:, None] * beta
Linv[:, 1:, 0] = g[:, None] * beta
Linv[:, 1:, 1:] = L[:, 1:, 1:]
s = np.where(P4[:, 3] >= 0, 1.0, -1.0)
b1 = np.einsum("nij,nj->ni", L, np.stack([np.ones(n), 0 * s, 0 * s, s], 1))[:, 1:]
b2v = np.einsum("nij,nj->ni", L, np.stack([np.ones(n), 0 * s, 0 * s, -s], 1))[:, 1:]
u = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
zax = u(u(b1) - u(b2v))
xax = u(-(u(b1) + u(b2v)))
yax = np.cross(zax, xax)
stt = np.sqrt(1 - ct_true ** 2)
ldir = stt[:, None] * (np.cos(phi_true)[:, None] * xax + np.sin(phi_true)[:, None] * yax) + ct_true[:, None] * zax
Eh = M / 2
neg_rest = np.concatenate([np.full((n, 1), Eh), Eh * ldir], 1)
pos_rest = np.concatenate([np.full((n, 1), Eh), -Eh * ldir], 1)
neg = np.einsum("nij,nj->ni", Linv, neg_rest)
pos = np.einsum("nij,nj->ni", Linv, pos_rest)


def kin(v):
    p = v[:, 1:]
    ptv = np.hypot(p[:, 0], p[:, 1])
    return ptv, np.arcsinh(p[:, 2] / ptv), np.arctan2(p[:, 1], p[:, 0])


a = kin(neg)
b = kin(pos)
c_out, phi_out = angles(a[0], a[1], a[2], b[0], b[1], b[2], mass=0.0)
dc = np.max(np.abs(c_out - ct_true))
dphi = np.max(np.abs(np.angle(np.exp(1j * (phi_out - phi_true)))))
report("1a angles round trip (200000 events, matrix boost made independently)", "max|dc|, max|dphi| < 1e-8",
       "max|dc|=%.3g max|dphi|=%.3g" % (dc, dphi), dc < 1e-8 and dphi < 1e-8)

# ---------- test 1b: sample averages recover coefficients ----------
coef = np.array([0.12, -0.08, 0.25, 0.10, 0.35, 0.02, -0.03, 0.04])
N = 3000000
cc = rng.uniform(-1, 1, N)
pp = rng.uniform(-np.pi, np.pi, N)
fm = fval(cc, pp, coef)
fmax = 2 + 1.6 * np.abs(coef).sum() + 0.3
acc = rng.uniform(0, fmax, N) < fm
cc, pp = cc[acc], pp[acc]
print("   accepted", len(cc), " (fmax bound ok:", fm.max() < fmax, ")")
est = estimators(cc, pp)
mean = est.mean(0)
err = est.std(0, ddof=1) / np.sqrt(len(cc))
pulls = (mean - coef) / err
for i in range(8):
    print("   A%d true %.4f got %.4f +- %.4f pull %.2f" % (i, coef[i], mean[i], err[i], pulls[i]))
report("1b averages recover made-up coefficients", "|pull| < 4 for each of 8", "max|pull|=%.2f" % np.abs(pulls).max(),
       np.abs(pulls).max() < 4)

# ---------- test 2: pT = 0, massless: c = s tanh((eta- - eta+)/2) ----------
n = 100000
em_ = rng.uniform(-2.4, 2.4, n)
ep_ = rng.uniform(-2.4, 2.4, n)
ptv = rng.uniform(5, 50, n)
ph = rng.uniform(-np.pi, np.pi, n)
# equal pT back to back in phi: pair has zero transverse momentum
c2, _ = angles(ptv, em_, ph, ptv, ep_, ph + np.pi, mass=0.0)
pz = ptv * np.sinh(em_) + ptv * np.sinh(ep_)
s2 = np.where(pz >= 0, 1.0, -1.0)
exp = s2 * np.tanh((em_ - ep_) / 2)
d2 = np.max(np.abs(c2 - exp))
report("2 pair with zero pT, massless: c = s tanh(d eta/2)", "max|diff| < 1e-9", "max|diff|=%.3g" % d2, d2 < 1e-9)

# ---------- test 3: tables ----------
n = 400000
gpt = np.exp(rng.uniform(0, np.log(200), n)) - 1
gpt = rng.gamma(2.0, 12.0, n)
gy_ = np.abs(rng.normal(0, 1.0, n))
gy_ = np.clip(gy_, 0, 2.39)
soft = rng.gamma(6.0, 4.0, n) + 3.6
hard = soft + rng.gamma(3.0, 8.0, n)
gx_ = np.log1p(gpt)
gu_ = cbin(soft, U_SOFT) * NH + cbin(hard, U_HARD)
A_ = np.ones(n)
idx_ = np.arange(n)
Ffac = 1.0 + 0.4 * np.exp(-0.5 * ((np.log1p(gpt) - np.log1p(15.0)) / 0.6) ** 2) - 0.1 * (gy_ / 2.4)   # smooth in pt and mild in y
Gfac = np.where(soft < 30, 1.0 + 0.5 * np.exp(-0.5 * ((soft - 12) / 4.0) ** 2) - 0.2 * (soft - 12) / 18 * (soft < 20), 1.0)
wt = Ffac * Gfac
tb = cbin(gpt, T_PT) * NY + cbin(gy_, T_Y)
ub = gu_
tT = np.bincount(tb, weights=wt, minlength=NPT * NY).reshape(NPT, NY)
vT = np.bincount(tb, minlength=NPT * NY).astype(float).reshape(NPT, NY)
tU = np.bincount(ub, weights=wt, minlength=NS * NH).reshape(NS, NH)
vU = np.bincount(ub, minlength=NS * NH).astype(float).reshape(NS, NH)
out = run_fit(A_, gx_, gy_, gu_, idx_, gpt, gy_, soft, hard, tT, vT, tU, vU, 20)
print("   closure chi2", out["closure"], "bins", out["nbins"])
print("   last-round max rel change", out["changes"][-1])
# compare to truth: weighted-hist ratio of truth over unweighted per bin (what the tables should be, up to overall norm)
ratioT_true = tT / np.maximum(np.bincount(tb, minlength=NPT * NY).reshape(NPT, NY), 1)
ratioU_true = tU / np.maximum(np.bincount(ub, minlength=NS * NH).reshape(NS, NH), 1)
Tm = out["T"]
Um = out["U"]
cnt = np.bincount(tb, minlength=NPT * NY).reshape(NPT, NY)
cntU = np.bincount(ub, minlength=NS * NH).reshape(NS, NH)
msk = cnt > 5000
# overall normalisation is shared between T and U; compare ratios of shapes after dividing by medians
# pair-pT factor (marginal over y) and softer-muon factor (marginal over harder)
Tm_pt = (Tm * cnt).sum(1) / np.maximum(cnt.sum(1), 1)
Tt_pt = tT.sum(1) / np.maximum(cnt.sum(1), 1)
good = cnt.sum(1) > 5000
rel_T = (Tm_pt[good] / Tt_pt[good])
rel_T = rel_T / np.median(rel_T)
Um_s = (Um * cntU).sum(1) / np.maximum(cntU.sum(1), 1)
Ut_s = tU.sum(1) / np.maximum(cntU.sum(1), 1)
goods = (cntU.sum(1) > 5000) & FREE[:, 0]
rel_U = (Um_s[goods] / Ut_s[goods])
rel_U = rel_U / np.median(rel_U)
print("   T pt-factor recovered/true (normalised) range: %.4f .. %.4f over %d bins" % (rel_T.min(), rel_T.max(), good.sum()))
print("   U soft-factor recovered/true (normalised) range: %.4f .. %.4f over %d bins" % (rel_U.min(), rel_U.max(), goods.sum()))
print("   fixed U bins stay 1:", np.all(Um[~FREE] == 1.0))
report("3 tables: closure small", "closure chi2 each < number of bins x 3", "%s with bins %s" % (np.round(out["closure"], 2), out["nbins"]),
       all(out["closure"][i] < 3 * max(out["nbins"][i], 1) for i in range(4)))
report("3 tables: factors recovered", "within 5 percent in well-populated bins", "T %.4f..%.4f U %.4f..%.4f" % (rel_T.min(), rel_T.max(), rel_U.min(), rel_U.max()),
       rel_T.min() > 0.95 and rel_T.max() < 1.05 and rel_U.min() > 0.95 and rel_U.max() < 1.05 and np.all(Um[~FREE] == 1.0))
print("ALL PASS" if all(res) else "SOME FAIL")
