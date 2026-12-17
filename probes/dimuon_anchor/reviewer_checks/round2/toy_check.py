"""Independent toy for the second-round reply. No project code, no project data.

J/psi-like pairs from an assumed parent spectrum, isotropic decay, muon pT>3.5, |eta|<2.4.
Checks: (A) what the rest-frame rebuild does; (B) width added per sigma_phi;
(C) cell-width Fisher in variance form and recovery of injected sigma_phi;
(D) per-event Fisher, with a 4-parameter family and with a free per-muon a(pT,eta).
"""
import numpy as np

rng = np.random.default_rng(7)
M0, MU = 3.0969, 0.1056584
ETA = np.array([0, 0.6, 1.2, 1.8, 2.4])
PT = np.array([3.5, 5, 8, 15, 40, 200])
N = 4_000_000

# --- parent and decay
pt = 26.0 * np.exp(0.55 * rng.standard_normal(N))
y = rng.uniform(-2.3, 2.3, N)
phi = rng.uniform(-np.pi, np.pi, N)
cos = rng.uniform(-1, 1, N); sin = np.sqrt(1 - cos ** 2); az = rng.uniform(-np.pi, np.pi, N)
ps = np.sqrt(M0 ** 2 / 4 - MU ** 2)
mt = np.sqrt(M0 ** 2 + pt ** 2)
P = np.stack([pt * np.cos(phi), pt * np.sin(phi), mt * np.sinh(y)], 1)
E = mt * np.cosh(y)


def boost(p, e, b):
    b2 = (b ** 2).sum(1); g = 1 / np.sqrt(1 - b2); bp = (b * p).sum(1)
    return p + ((g - 1) * bp / b2 + g * e)[:, None] * b, g * (e + bp)


beta = P / E[:, None]
rest = np.stack([ps * sin * np.cos(az), ps * sin * np.sin(az), ps * cos], 1)
p1, _ = boost(rest, np.full(N, M0 / 2), beta)
p2, _ = boost(-rest, np.full(N, M0 / 2), beta)


def kin(p):
    t = np.hypot(p[:, 0], p[:, 1])
    return t, np.arcsinh(p[:, 2] / t), np.arctan2(p[:, 1], p[:, 0])


t1, e1, f1 = kin(p1); t2, e2, f2 = kin(p2)
ok = (t1 > 3.5) & (t2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
t1, e1, f1, t2, e2, f2 = [x[ok] for x in (t1, e1, f1, t2, e2, f2)]
print(f"pairs {ok.sum():,}; median muon pT {np.median(np.r_[t1, t2]):.1f}, "
      f"median opening dR {np.median(np.hypot(e1 - e2, np.angle(np.exp(1j * (f1 - f2))))):.3f}")


def p4(t, e, f):
    return np.stack([t * np.cos(f), t * np.sin(f), t * np.sinh(e)], 1)


def mass(t1, e1, f1, t2, e2, f2):
    a, b = p4(t1, e1, f1), p4(t2, e2, f2)
    ea = np.sqrt((a ** 2).sum(1) + MU ** 2); eb = np.sqrt((b ** 2).sum(1) + MU ** 2)
    return np.sqrt((ea + eb) ** 2 - ((a + b) ** 2).sum(1))


def smear(a0, bb, se, sf, r):
    n = t1.size
    s1 = np.sqrt(a0 ** 2 + (bb * t1) ** 2); s2 = np.sqrt(a0 ** 2 + (bb * t2) ** 2)
    return (t1 * (1 + r.normal(0, 1, n) * s1), e1 + r.normal(0, se, n), f1 + r.normal(0, sf, n),
            t2 * (1 + r.normal(0, 1, n) * s2), e2 + r.normal(0, se, n), f2 + r.normal(0, sf, n))


# --- (A) rest-frame rebuild, same algorithm as rescale_mass_4vec
print("\n(A) rebuild of smeared pairs")
st = smear(0.009, 3.3e-4, 3e-4, 1e-4, np.random.default_rng(1))
a, b = p4(*st[:3]), p4(*st[3:])
ea = np.sqrt((a ** 2).sum(1) + MU ** 2); eb = np.sqrt((b ** 2).sum(1) + MU ** 2)
PP = a + b; EE = ea + eb; mm = np.sqrt(EE ** 2 - (PP ** 2).sum(1)); bt = PP / EE[:, None]
ra, _ = boost(a, ea, -bt); rb, _ = boost(b, eb, -bt)
sc = np.sqrt(M0 ** 2 / 4 - MU ** 2) / np.sqrt((ra ** 2).sum(1))
na, _ = boost(ra * sc[:, None], np.full(ra.shape[0], M0 / 2), bt)
nb, _ = boost(rb * sc[:, None], np.full(rb.shape[0], M0 / 2), bt)
ta, ena, fa = kin(na); s = M0 / mm
print(f"  rms[muon pT scale / (m0/m) - 1] = {np.std(ta / st[0] / s - 1):.2e}")
print(f"  rms[pair pT scale / (m0/m) - 1] = {np.std(np.hypot(*(na + nb)[:, :2].T) / np.hypot(*PP[:, :2].T) / s - 1):.2e}")
print(f"  rms[m0/m - 1] = {np.std(s - 1):.4f}  (so pair pT is NOT preserved at this level)")
print(f"  rms[lab phi shift]  = {np.std(np.angle(np.exp(1j * (fa - st[2])))):.2e} rad")
print(f"  rms[rebuilt phi - true phi] = {np.std(np.angle(np.exp(1j * (fa - f1)))):.2e} rad (injected 1e-4)")


# --- per-event derivative factors
def g_factors(t1, e1, f1, t2, e2, f2):
    de = e1 - e2; df = f1 - f2
    D = 2 * (np.cosh(de) - np.cos(df))
    return 2 * (np.sinh(de) / D) ** 2, 2 * (np.sin(df) / D) ** 2


ge, gf = g_factors(t1, e1, f1, t2, e2, f2)
G_a = 0.25 * 2 * np.ones_like(t1)
G_b = 0.25 * (t1 ** 2 + t2 ** 2)
abseta = 0.5 * (np.abs(e1) + np.abs(e2)); apt = 0.5 * (t1 + t2)
ic = np.clip(np.digitize(abseta, ETA) - 1, 0, 3) * 5 + np.clip(np.digitize(apt, PT) - 1, 0, 4)

# --- (B) added width on J/psi, inclusive
print("\n(B) added mass width at the reference point [MeV], then scaling with sigma_phi")
th0 = (0.009, 3.3e-4, 3e-4, 1e-4)
v0 = np.array([t ** 2 for t in th0])
for name, val in (("pT", (v0[0] * G_a + v0[1] * G_b).mean()), ("eta", v0[2] * ge.mean()),
                  ("phi(1e-4)", v0[3] * gf.mean()), ("phi(3e-4)", 9e-8 * gf.mean()),
                  ("phi(1e-3)", 1e-6 * gf.mean())):
    print(f"  {name:10s} {1e3 * M0 * np.sqrt(val):6.2f}")
for sf in (1e-4, 3e-4, 1e-3):
    m = mass(*smear(0.009, 3.3e-4, 3e-4, sf, np.random.default_rng(3)))
    print(f"  MC full width sigma_phi={sf:.0e}: {1e3 * np.std(m):.2f} MeV")

# --- (C) cell widths, linear in variances: w_c^2/m^2 = sum v_k G_ck
cells = [c for c in range(20) if (ic == c).sum() > 500]
G = np.array([[G_a[ic == c].mean(), G_b[ic == c].mean(), ge[ic == c].mean(), gf[ic == c].mean()] for c in cells])
print(f"\n(C) {len(cells)} cells. Marginal 1-sigma, flat 1% per cell, 4-parameter family")


def marginal(vt, rel=0.01, G=G):
    w2 = G @ vt
    J = G / (2 * w2)[:, None]               # d ln w / d v
    F = J.T @ J / rel ** 2
    C = np.linalg.inv(F)
    return np.sqrt(np.diag(C))


names = ("a0", "b", "s_eta", "s_phi")
for sf in (1e-4, 3e-4, 1e-3):
    vt = np.array([th0[0] ** 2, th0[1] ** 2, th0[2] ** 2, sf ** 2])
    sv = marginal(vt)
    th = np.sqrt(vt)
    print(f"  sigma_phi={sf:.0e}: rel. width " + "  ".join(f"{n} {100 * s / (2 * v):.2f}%" for n, s, v in zip(names, sv, vt))
          + f"   | sigma(phi^2)={sv[3]:.2e}")
    # recovery with noisy anchors (non-negative variance)
    from_r = np.random.default_rng(11)
    w2 = G @ vt
    rec = []
    J = G / w2[:, None]
    for _ in range(400):
        y = np.log(w2) + from_r.normal(0, 0.02, len(cells))
        v = vt.copy()
        for _ in range(6):
            r = y - np.log(G @ v)
            Jt = G / (G @ v)[:, None]
            v = v + np.linalg.lstsq(Jt, r, rcond=None)[0]
            v = np.maximum(v, 1e-14)
        rec.append(np.sqrt(v[3]))
    rec = np.array(rec)
    print(f"      family fit, 400 noisy-anchor toys: recovered sigma_phi median {np.median(rec):.2e}, 16-84% [{np.percentile(rec, 16):.2e}, {np.percentile(rec, 84):.2e}]")

# free per-cell a: one a^2 per (cell) + eta + phi => J singular by counting
print(f"  free a in each of {len(cells)} cells plus s_eta, s_phi: {len(cells) + 2} unknowns, {len(cells)} widths -> exact null space, dim {2}")

# --- (D) per-event Fisher: variance of Gaussian, F_kl = sum g_k g_l / (2 sigma_i^4)
NSIG = 3.2e6
print(f"\n(D) per-event Fisher scaled to N={NSIG:.1e} signal pairs, background ignored, Gaussian core")
for sf in (1e-4, 3e-4):
    vt = np.array([th0[0] ** 2, th0[1] ** 2, th0[2] ** 2, sf ** 2])
    Gi = np.stack([G_a, G_b, ge, gf], 1)
    s2 = Gi @ vt
    F = (Gi / s2[:, None]).T @ (Gi / s2[:, None]) / 2 * NSIG / len(s2)
    sv = np.sqrt(np.diag(np.linalg.inv(F)))
    print(f"  4-param, sigma_phi={sf:.0e}: sigma_phi rel {100 * sv[3] / (2 * vt[3]):.2f}%")

    # free per-muon a^2 on the same grid (muon's own pT, |eta|), so a(pT,eta) cannot mimic phi
    def mbin(t, e):
        return np.clip(np.digitize(np.abs(e), ETA) - 1, 0, 3) * 5 + np.clip(np.digitize(t, PT) - 1, 0, 4)
    b1, b2 = mbin(t1, e1), mbin(t2, e2)
    nb = 20
    a_true = np.sqrt(th0[0] ** 2 + (th0[1] * np.array([[np.sqrt(PT[i] * PT[i + 1])] * 1 for i in range(5)]).ravel()) ** 2)
    v_mu = np.tile(a_true ** 2, 4)
    sub = rng.choice(t1.size, min(600_000, t1.size), replace=False)
    A = np.zeros((sub.size, nb + 2))
    A[np.arange(sub.size), b1[sub]] += 0.25
    A[np.arange(sub.size), b2[sub]] += 0.25
    A[:, nb] = ge[sub]; A[:, nb + 1] = gf[sub]
    vv = np.r_[v_mu, vt[2], vt[3]]
    s2 = A @ vv
    W = A / s2[:, None]
    F = W.T @ W / 2 * NSIG / sub.size
    keep = np.where(np.diag(F) > 0)[0]
    Cv = np.linalg.pinv(F[np.ix_(keep, keep)])
    print(f"  free per-muon a (20 bins)+s_eta+s_phi: s_eta rel {100 * np.sqrt(Cv[-2, -2]) / (2 * vt[2]):.2f}%, "
          f"sigma_phi rel {100 * np.sqrt(Cv[-1, -1]) / (2 * vt[3]):.2f}%  (stat only)")
    # systematic: a 0.5% mis-modelled a^2 pattern ~ scale with pT1/pT2 asymmetry
    print(f"     share of gf variance in the sample: rms(f_i)/mean(f_i) = {np.std(vt[3] * gf[sub] / s2) / np.mean(vt[3] * gf[sub] / s2):.2f}, mean f_i = {np.mean(vt[3] * gf[sub] / s2):.4f}")
