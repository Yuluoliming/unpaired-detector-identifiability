# Second independent review of section 6: the expected centre m and the matrix A, analytic in a linear world.
# Same synthetic world as toy_fit.py (rebuilt here; nothing imported).  ASCII output.
#
# true centre of the fit when S comes from a sample independent of J:  (G + P^-1)^-1 G theta*,  G = J^T C^-1 Jt
# m_op  : reference model on both sides of a noise-free fit            (F + P^-1)^-1 F theta*
# m_lin : the formula of 6.4                                           (F - T + P^-1)^-1 (F - T) theta*
# m_2   : a second, independent reference model on both sides          (X + P^-1)^-1 X theta*,  X = J^T C^-1 J2
# pull width = sqrt(true variance / stated variance), stated = A^-1 F A^-1 with A = F - T_used + P^-1 or X_sym + P^-1
import math
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261125)
N, NP = 300, 5
NAMES = ("p0 rho~0.10", "p1 rho~0.70", "p2 rho~0.995", "p3 corr,det", "p4 corr,part")


def world(share, corr):
    c = np.exp(rng.uniform(-1.0, 1.0, N))
    q, _ = np.linalg.qr(rng.standard_normal((N, NP)))
    f = np.array([10.0, 1.02, 0.10, 10.0, 3.0])
    jw = np.empty((N, NP))
    for k in range(4):
        jw[:, k] = f[k] * q[:, k]
    jw[:, 4] = f[4] * (corr * q[:, 3] + math.sqrt(1 - corr ** 2) * q[:, 4])
    jt = jw * np.sqrt(c)[:, None]
    ft = jt.T @ (jt / c[:, None])
    return c, jt, share * np.diag(ft) / N


def study(share, corr, nref=400):
    c, jt, tau = world(share, corr)
    sc = np.sqrt(c)
    eye = np.eye(NP)
    t_true = np.diag(tau * N)
    names = ("m_op", "m_lin", "m_lin T+40%", "m_2")
    dm = {k: [] for k in names}
    wd = {k: [] for k in ("T exact", "T +40%", "T -40%", "T x3", "cross product")}
    npd = 0
    for _ in range(nref):
        j = jt + rng.standard_normal((N, NP)) * sc[:, None] * np.sqrt(tau)[None]
        j2 = jt + rng.standard_normal((N, NP)) * sc[:, None] * np.sqrt(tau)[None]
        jc = j / c[:, None]
        f = j.T @ jc
        g = jc.T @ jt
        x = jc.T @ j2
        at = g + eye
        cov_true = np.linalg.solve(at, np.linalg.solve(at, f).T).T          # A_t^-1 F A_t^-T
        sd = np.sqrt(np.diag(cov_true))
        theta = np.array([3.0, 3.0, 0.0, 3.0, -3.0]) * sd
        theta[2] = 1.0
        m_true = np.linalg.solve(at, g @ theta)
        dm["m_op"].append((np.linalg.solve(f + eye, f @ theta) - m_true) / sd)
        dm["m_lin"].append((np.linalg.solve(f - t_true + eye, (f - t_true) @ theta) - m_true) / sd)
        dm["m_lin T+40%"].append((np.linalg.solve(f - 1.4 * t_true + eye, (f - 1.4 * t_true) @ theta) - m_true) / sd)
        dm["m_2"].append((np.linalg.solve(x + eye, x @ theta) - m_true) / sd)
        for label, a in (("T exact", f - t_true + eye), ("T +40%", f - 1.4 * t_true + eye), ("T -40%", f - 0.6 * t_true + eye),
                         ("T x3", f - 3.0 * t_true + eye), ("cross product", 0.5 * (x + x.T) + eye)):
            if np.linalg.eigvalsh(0.5 * (a + a.T)).min() <= 0:
                npd += 1
                wd[label].append(np.full(NP, np.nan))
                continue
            ai = np.linalg.inv(a)
            wd[label].append(sd / np.sqrt(np.diag(ai @ f @ ai)))
    print("noise share %.2f, correlation of p3 and p4 in J %.2f; generalised share of T in F_true along the weakest direction: %.2f" % (
        share, corr, float(np.max(np.linalg.eigvals(np.linalg.solve(jt.T @ (jt / c[:, None]), t_true)).real))))
    print("  error of the centre in units of the true sd of the fit (injection +3, +3, 1 prior, +3, -3): mean and rms over %d references" % nref)
    for k in names:
        a = np.array(dm[k])
        print("    %-12s " % k + "  ".join("%+.3f / %.3f" % (a[:, p].mean(), math.sqrt(np.mean(a[:, p] ** 2))) for p in range(NP)))
    print("  pull width (true sd / stated sd): mean and sd over references;  P(pass criterion 1 coverage) at the mean width")
    for k in wd:
        a = np.array(wd[k])
        row = []
        for p in range(NP):
            wmean = np.nanmean(a[:, p])
            pin = stats.norm.cdf(1 / wmean) - stats.norm.cdf(-1 / wmean)
            pin2 = stats.norm.cdf(1.96 / wmean) - stats.norm.cdf(-1.96 / wmean)
            ppass = (stats.binom.cdf(161, 200, pin) - stats.binom.cdf(109, 200, pin)) * stats.binom.sf(176, 200, pin2)
            row.append("%.3f +- %.3f (%.2f)" % (wmean, np.nanstd(a[:, p]), ppass))
        print("    %-14s " % k + "  ".join(row))
    if npd:
        print("  matrices A that were not positive definite: %d" % npd)
    print()


for share, corr in ((0.05, 0.90), (0.03, 0.95), (0.01, 0.95), (0.03, 0.0)):
    study(share, corr)
