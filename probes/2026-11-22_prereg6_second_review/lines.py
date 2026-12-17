# Second independent review of section 6 of the pre-registration draft: the numerical lines, re-derived.
# Self-contained (numpy, scipy).  Synthetic only; no project code, no data.  ASCII output.
import math
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(20261122)
print("== lines of criterion 1 and 2 ==")
alpha_tot = 0.003
n_tests = 36
a = alpha_tot / n_tests
z = stats.norm.isf(a / 2.0)
print("per-test two-sided level %.3e  z = %.4f" % (a, z))
for n in (200, 50):
    print("n = %3d: line of |mean pull| = z/sqrt(n) = %.4f" % (n, z / math.sqrt(n)))

p68 = stats.norm.cdf(1.0) - stats.norm.cdf(-1.0)
p95 = stats.norm.cdf(1.96) - stats.norm.cdf(-1.96)
print("p(|x|<=1) = %.5f  p(|x|<=1.96) = %.5f" % (p68, p95))


def accept(n, p, tail):
    """Largest acceptance region [lo, hi] with P(X < lo) <= tail and P(X > hi) <= tail."""
    k = np.arange(n + 1)
    cdf = stats.binom.cdf(k, n, p)
    sf = stats.binom.sf(k, n, p)
    lo = int(k[cdf > tail][0])
    hi = int(k[sf <= tail][0])
    return lo, hi


for n, s_lo, s_hi, s_95 in ((200, 110, 161, 177), (50, 21, 46, 40)):
    lo, hi = accept(n, p68, a / 2.0)
    lo1, _ = accept(n, p95, a / 2.0)
    lo1b, _ = accept(n, p95, a)
    print("n = %3d  68%%: mine [%d, %d]  stated [%d, %d]   P(X<%d)=%.2e P(X>%d)=%.2e" % (
        n, lo, hi, s_lo, s_hi, s_lo, stats.binom.cdf(s_lo - 1, n, p68), s_hi, stats.binom.sf(s_hi, n, p68)))
    print("         95%%: mine >= %d (tail a/2) or >= %d (tail a)  stated >= %d   P(X<%d)=%.2e" % (
        lo1, lo1b, s_95, s_95, stats.binom.cdf(s_95 - 1, n, p95)))
    pf = a + stats.binom.cdf(s_lo - 1, n, p68) + stats.binom.sf(s_hi, n, p68) + stats.binom.cdf(s_95 - 1, n, p95)
    print("         union bound, one parameter, three tests: %.2e" % pf)
    if n == 200:
        print("         12 parameters: <= %.4f" % (12 * pf))
    else:
        print("         11 parameters: <= %.4f" % (11 * pf))

print()
print("== other lines ==")
print("chi2 12 dof, 99.7%%: %.3f  (stated 29.8)" % stats.chi2.ppf(0.997, 12))
print("t 9 dof, two-sided 0.003/12: %.3f  (stated 5.83);  with 10 parameters: %.3f" % (
    stats.t.isf(0.003 / 12 / 2, 9), stats.t.isf(0.003 / 10 / 2, 9)))
for nu in (924, 936 - 12, 168 * 3 - 12):
    q = stats.chi2.ppf(0.95, nu)
    lam = optimize.brentq(lambda l: stats.ncx2.sf(q, nu, l) - 0.90, 1.0, 2000.0)
    print("nu = %d: lambda for 90%% detection at the central 95%% quantile = %.1f" % (nu, lam))
print("J/psi pairs: 1935573 * 385185 / 5138589 = %.1f  (stated 145,089)" % (1935573 * 385185 / 5138589))
print("variance of a variance from 200 samples: sqrt(2/199) = %.3f" % math.sqrt(2 / 199))
n_pe = 200 + 12 * 4 * 50 + 12 * 50 + 50 + 2 * 50 + 4 * 50
print("kernel-world pseudo-experiments, +10 for all 12: %d; in-family reference set: %d" % (n_pe, 200 + 2400))

print()
print("== what criterion 1 can and cannot see (200 pooled pulls, lines 0.28 / 110..161 / >=177) ==")


def pass_prob(shift_plus, shift_minus, width, n_mc=40000):
    """Pooled 200 pulls: 100 with mean shift_plus, 100 with mean shift_minus, common width."""
    x = rng.standard_normal((n_mc, 200)) * width
    x[:, :100] += shift_plus
    x[:, 100:] += shift_minus
    m = np.abs(x.mean(axis=1)) <= 0.28
    c1 = np.count_nonzero(np.abs(x) <= 1.0, axis=1)
    c2 = np.count_nonzero(np.abs(x) <= 1.96, axis=1)
    return float(np.mean(m & (c1 >= 110) & (c1 <= 161) & (c2 >= 177)))


print("common bias b (same sign in all four injections):")
for b in (0.0, 0.1, 0.15, 0.2, 0.3, 0.4):
    print("  b = %.2f: pass %.4f" % (b, pass_prob(b, b, 1.0)))
print("pull width w (errors wrong by a factor):")
for w in (0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
    print("  w = %.2f: pass %.4f" % (w, pass_prob(0.0, 0.0, w)))
print("response wrong by a fraction f (recovered - m = -f * theta*), injections +3, -3, +3, -3 pooled:")
for f in (0.05, 0.10, 0.20, 0.25, 0.30, 0.40):
    print("  f = %.2f: pulls shifted by -/+ %.2f: pass %.4f;  signed mean test (mean of sign*pull <= 0.28): pass %.4f" % (
        f, 3 * f, pass_prob(-3 * f, 3 * f, 1.0),
        float(stats.norm.cdf((0.28 - 3 * f) * math.sqrt(200)) - stats.norm.cdf((-0.28 - 3 * f) * math.sqrt(200)))))

print()
print("== criterion 4: |D - m| <= 0.10 |theta*| + e, e = sd of ten paired differences / sqrt(10) ==")
print("r = 0.10 |theta*| / (true error of D);  off = true (D - m) in units of that error")
n_mc = 2000000
zz = rng.standard_normal(n_mc)
ss = np.sqrt(rng.chisquare(9, n_mc) / 9.0)
for r in (0.36, 1.0, 1.6, 2.3, 2.9, 5.0, 8.0):
    out = []
    for off in (0.0, -0.5 * r, -0.6 * r):
        out.append(float(np.mean(np.abs(zz + off) > r + ss)))
    print("  r = %.2f: fail with a correct kernel %.4f; with a true response deficit of 5%% %.4f; of 6%% %.4f" % (r, *out))

print()
print("== criterion 3: mean of 50 within 2 single-fit errors ==")
print("sd of the mean of 50 pulls = %.3f; the line is at %.1f of it" % (1 / math.sqrt(50), 2 * math.sqrt(50)))
print("line by the 99.7%% rule (4 injected parameters, two-sided): %.2f single-fit errors" % (
    stats.norm.isf(0.003 / 4 / 2) / math.sqrt(50)))

print()
print("== criterion 2, first clause: mean of eps_g0 below 0.5 prior, rho = 0.998 ==")
rho = 0.998
print("expected centre = (1 - rho^2) = %.4f prior; sd of one fit = rho*sqrt(1-rho^2) = %.4f prior; of the mean of 50: %.4f" % (
    1 - rho ** 2, rho * math.sqrt(1 - rho ** 2), rho * math.sqrt(1 - rho ** 2) / math.sqrt(50)))
for rho in (0.9, 0.8, 0.75, 0.7071, 0.65):
    print("  the clause starts to fail only if the true rho is below 0.707; rho = %.3f gives centre %.3f prior" % (rho, 1 - rho ** 2))
