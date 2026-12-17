"""Toy: analytic cell Fisher at theta0 vs at the fitted family point (a0, s, b, s_eta, s_phi); best-4 structure."""
import itertools
import math

import numpy as np

rng = np.random.default_rng(7)
M0, MU = 3.0969, 0.1056584
ETA = np.array([0, 0.6, 1.2, 1.8, 2.4]); PT = np.array([3.5, 5, 8, 15, 40, 200])
N = 6_000_000
pt = 26.0 * np.exp(0.55 * rng.standard_normal(N)); y = rng.uniform(-2.3, 2.3, N); phi = rng.uniform(-np.pi, np.pi, N)
c = rng.uniform(-1, 1, N); s = np.sqrt(1 - c ** 2); az = rng.uniform(-np.pi, np.pi, N)
ps = np.sqrt(M0 ** 2 / 4 - MU ** 2); mt = np.sqrt(M0 ** 2 + pt ** 2)
P = np.stack([pt * np.cos(phi), pt * np.sin(phi), mt * np.sinh(y)], 1); E = mt * np.cosh(y); bt = P / E[:, None]


def boost(p, e, b):
    b2 = (b ** 2).sum(1); g = 1 / np.sqrt(1 - b2); bp = (b * p).sum(1)
    return p + ((g - 1) * bp / b2 + g * e)[:, None] * b


rest = np.stack([ps * s * np.cos(az), ps * s * np.sin(az), ps * c], 1)
p1 = boost(rest, np.full(N, M0 / 2), bt); p2 = boost(-rest, np.full(N, M0 / 2), bt)


def kin(p):
    t = np.hypot(p[:, 0], p[:, 1]); return t, np.arcsinh(p[:, 2] / t), np.arctan2(p[:, 1], p[:, 0])


t1, e1, f1 = kin(p1); t2, e2, f2 = kin(p2)
ok = (t1 > 3.5) & (t2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
t1, e1, f1, t2, e2, f2 = [x[ok] for x in (t1, e1, f1, t2, e2, f2)]
ab = .5 * (np.abs(e1) + np.abs(e2)); ap = .5 * (t1 + t2)
ic = np.clip(np.digitize(ab, ETA) - 1, 0, 3) * 5 + np.clip(np.digitize(ap, PT) - 1, 0, 4)
de = e1 - e2; df = f1 - f2; D = 2 * (np.cosh(de) - np.cos(df))
ge = 2 * (np.sinh(de) / D) ** 2; gf = 2 * (np.sin(df) / D) ** 2
cells = [q for q in range(20) if (ic == q).sum() > 500]


def G(si):
    """cell-mean coefficients of (a0^2, b^2, s_eta^2, s_phi^2) with a(eta)=a0(1+si eta^2)."""
    ga = .25 * ((1 + si * e1 ** 2) ** 2 + (1 + si * e2 ** 2) ** 2); gb = .25 * (t1 ** 2 + t2 ** 2)
    return np.array([[ga[ic == q].mean(), gb[ic == q].mean(), ge[ic == q].mean(), gf[ic == q].mean()] for q in cells])


def report(label, th, si):
    v = np.array(th) ** 2; Gm = G(si); w2 = Gm @ v
    Jn = (Gm * v) / w2[:, None]                # d ln w / d ln theta
    F = Jn.T @ Jn / 1e-4
    mar = 100 * np.sqrt(np.diag(np.linalg.inv(F)))
    print(f"{label}: cell widths MeV by |eta| row at 8-15 GeV:", [round(1e3 * M0 * math.sqrt(w2[cells.index(5 * i + 2)]), 1) for i in range(4)])
    print("   marginal % (flat 1%): " + " ".join(f"{n} {m:.2f}" for n, m in zip(("a0", "b", "eta", "phi"), mar)), f" cond {np.linalg.cond(Jn):.0f}")
    print("   phi variance share by pT row (mean over |eta|) %:", [round(100 * Jn[[j for j, q in enumerate(cells) if q % 5 == p], 3].mean(), 3) for p in range(5)])
    cs = np.array([q % 5 for q in cells])
    drop = cs != 4; tr = np.isin(cs, [1, 2, 3])
    for nm, sel in (("no 40-200", drop), ("12 train", tr)):
        print(f"   {nm}: marginal % " + " ".join(f"{m:.1f}" for m in 100 * np.sqrt(np.diag(np.linalg.pinv(Jn[sel].T @ Jn[sel] / 1e-4)))))
    res = []
    for S in itertools.combinations(range(len(cells)), 4):
        ev = np.linalg.eigvalsh(Jn[list(S)].T @ Jn[list(S)] / 1e-4)
        res.append((1 / math.sqrt(max(ev[0], 1e-30)), S))
    res.sort(); vv = np.array([r[0] for r in res])
    print(f"   worst-dir sd (rel units): 20-cell {1 / math.sqrt(np.linalg.eigvalsh(F)[0]):.1f}, best4 {vv[0]:.1f}, median4 {np.median(vv):.1f}; best4 cells {[(cells[i] // 5, cells[i] % 5) for i in res[0][1]]}")


report("theta0 (no eta dependence)", (0.009, 3.3e-4, 3e-4, 1e-4), 0.0)
report("fitted family (a0 .913%, s .406, b 3.40e-4, s_eta 3.25e-4, s_phi 1e-4)", (0.00913, 3.40e-4, 3.25e-4, 1e-4), 0.406)
