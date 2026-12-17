"""Toy: analytic vs numerical d ln(width)/d ln(theta) per cell, using the same recipe as fisher_rank.py.

Same step (5%), same N_PER_CELL (20000), same common random numbers, same soft-core estimator (h=3% m0),
in float64 and float32. Also the estimator gap: soft-core vs a Gaussian fit on non-Gaussian shapes.
"""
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


def mass(t1, e1, f1, t2, e2, f2):
    px1, py1, pz1 = t1 * np.cos(f1), t1 * np.sin(f1), t1 * np.sinh(e1)
    px2, py2, pz2 = t2 * np.cos(f2), t2 * np.sin(f2), t2 * np.sinh(e2)
    a = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU ** 2); b = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU ** 2)
    return np.sqrt((a + b) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2)


def soft(m, dtype):
    m = m.astype(dtype); h = dtype(0.03 * M0); m0 = dtype(M0)
    w = np.exp(-0.5 * ((m - m0) / h) ** 2)
    ws = np.add.accumulate(w)[-1]                 # plain running sum, as a worst case for float32
    mu = np.add.accumulate(w * m)[-1] / ws
    v = np.add.accumulate(w * (m - mu) ** 2)[-1] / ws
    return float(np.sqrt(v * h * h / (h * h - v)))


def width(idx, th, dtype, seed=5):
    a0, b, se, sf = th; r = np.random.default_rng(seed); n = idx.size
    out = []
    for t, e, f in ((t1, e1, f1), (t2, e2, f2)):
        tt, ee, ff = t[idx], e[idx], f[idx]
        out += [tt * (1 + r.normal(0, np.sqrt(a0 ** 2 + (b * tt) ** 2))), ee + r.normal(0, se, n), ff + r.normal(0, sf, n)]
    return soft(mass(*out), dtype)


th0 = np.array([0.009, 3.3e-4, 3e-4, 1e-4]); names = ("a0", "b", "eta", "phi")
de = e1 - e2; df = f1 - f2; D = 2 * (np.cosh(de) - np.cos(df))
G = np.stack([0.5 * np.ones_like(t1), .25 * (t1 ** 2 + t2 ** 2), 2 * (np.sinh(de) / D) ** 2, 2 * (np.sin(df) / D) ** 2], 1)
cells = [q for q in range(20) if (ic == q).sum() > 500]
pick = np.random.default_rng(0)
An, Nu64, Nu32, W = [], [], [], []
for q in cells:
    all_i = np.where(ic == q)[0]
    idx = pick.choice(all_i, min(20000, all_i.size), replace=False)
    g = G[all_i].mean(0); v = g * th0 ** 2; An.append(v / v.sum())   # d ln w/d ln theta_k = share of variance
    row64, row32 = [], []
    for k in range(4):
        h = max(th0[k] * .05, 1e-6); tp = th0.copy(); tp[k] += h; tm = th0.copy(); tm[k] -= h
        row64.append((width(idx, tp, np.float64) - width(idx, tm, np.float64)) / (2 * h) * th0[k] / width(idx, th0, np.float64))
        row32.append((width(idx, tp, np.float32) - width(idx, tm, np.float32)) / (2 * h) * th0[k] / width(idx, th0, np.float32))
    Nu64.append(row64); Nu32.append(row32); W.append(width(idx, th0, np.float64))
An, Nu64, Nu32 = map(np.array, (An, Nu64, Nu32))
print("cell(ieta,ipt)  n-share  phi: analytic%  num64%  num32%   | eta: analytic% num64% num32%")
for j, q in enumerate(cells):
    print(f"  ({q // 5},{q % 5}) w={W[j] * 1e3:5.1f}  {100 * An[j, 3]:7.3f} {100 * Nu64[j, 3]:7.3f} {100 * Nu32[j, 3]:7.3f}  |  {100 * An[j, 2]:7.3f} {100 * Nu64[j, 2]:7.3f} {100 * Nu32[j, 2]:7.3f}")


def marg(Jx, rel=.01):
    return 100 * np.sqrt(np.diag(np.linalg.inv(Jx.T @ Jx / rel ** 2)))


for n, Jx in (("analytic", An), ("numeric f64", Nu64), ("numeric f32", Nu32)):
    print(f"{n:12s} marginal % " + " ".join(f"{a} {m:.2f}" for a, m in zip(names, marg(Jx))) + f"  cond {np.linalg.cond(Jx):.0f}")
drop = np.array([q % 5 != 4 for q in cells])
print("analytic, no 40-200 cells: marginal % " + " ".join(f"{a} {m:.2f}" for a, m in zip(names, marg(An[drop]))))

# --- estimator gap on non-Gaussian shapes
print("\nsoft-core (h=93 MeV) vs Gaussian-core fit (iterated +-1.5 sigma fit by moments) on a two-component shape")
r = np.random.default_rng(3)


def gfit(x):
    # binned Gaussian+quadratic-free least squares on log counts near the peak, the core a histogram fit locks on to
    h, ed = np.histogram(x, bins=np.arange(-0.45, 0.45, 0.002)); c = .5 * (ed[1:] + ed[:-1])
    s = np.std(x[np.abs(x) < .2])
    for _ in range(8):
        sel = (np.abs(c) < 1.5 * s) & (h > 10)
        p = np.polyfit(c[sel], np.log(h[sel]), 2, w=np.sqrt(h[sel]))
        s = np.sqrt(-1 / (2 * p[0]))
    return s


for core, ftail, ratio in ((.0225, 0, 1), (.0225, .3, 2.0), (.0225, .5, 2.0), (.065, 0, 1), (.065, .3, 1.5)):
    n = 600000
    x = r.normal(0, core, n) * np.where(r.random(n) < ftail, ratio, 1.0)
    print(f"  core {core * 1e3:5.1f} f {ftail:.1f} ratio {ratio:.1f}: soft {1e3 * soft(x + M0, np.float64):6.1f}  gauss-core {1e3 * gfit(x):6.1f}  std {1e3 * x.std():6.1f}")
