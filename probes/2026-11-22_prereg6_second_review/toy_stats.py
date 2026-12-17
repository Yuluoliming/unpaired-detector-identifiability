# Second independent review of section 6: synthetic checks of claims (a), (f), (g).
# Self-contained (numpy, scipy).  No project code, no data.  ASCII output.
import math
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261124)

# ----------------------------------------------------------------------------- (a) sd against variance / (n - 1)
print("== (a) bias of the sd (divisor n) and of the variance (divisor n - 1), in units of (value / n) ==")


def z_like(size):
    """Breit-Wigner (half-width 1.25) convolved with a Gaussian of 1.5, kept inside +-10: a Z-like window."""
    out = np.empty(0)
    while out.size < size:
        x = stats.cauchy.rvs(scale=1.25, size=2 * size, random_state=rng) + rng.normal(0.0, 1.5, 2 * size)
        out = np.concatenate([out, x[np.abs(x) < 10.0]])
    return out[:size]


for label, draw in (("Gaussian", lambda s: rng.standard_normal(s)), ("Z-like window", z_like)):
    big = draw(4000000)
    sd_true, var_true = big.std(), big.var()
    kurt = float(np.mean((big - big.mean()) ** 4) / var_true ** 2)
    for n in (100, 200, 500):
        reps = 40000
        x = draw(n * reps).reshape(reps, n)
        sd_n = x.std(axis=1, ddof=0)
        v_u = x.var(axis=1, ddof=1)
        print("  %-14s kurtosis %.2f  n = %3d: sd bias %+.3f (expected -(kurt+3)/8 = %+.3f; error %.3f)   variance/(n-1) bias %+.3f (error %.3f)" % (
            label, kurt, n, (sd_n.mean() / sd_true - 1) * n, -(kurt + 3) / 8,
            sd_n.std() / sd_true / math.sqrt(reps) * n, (v_u.mean() / var_true - 1) * n, v_u.std() / var_true / math.sqrt(reps) * n))

print()
print("== (a) a width scale kappa fitted over 156 bins of 100 to 500 Gaussian entries; model side exact ==")
nb = 156
mean_n = rng.uniform(100, 500, nb)
reps = 20000
res = {"sd, divisor n": [], "variance, divisor n-1": [], "sd from variance n-1": []}
n = rng.poisson(mean_n, (reps, nb))
chi = rng.chisquare(n - 1)                                  # (n - 1) s^2 / sigma^2 for Gaussian entries
s2_unb = chi / (n - 1)
sd_n = np.sqrt(chi / n)
w_sd = 2.0 * mean_n                                         # 1 / var of sd/sigma = 2 n   (weights fixed, from the model)
w_var = mean_n / 2.0                                        # 1 / var of s^2/sigma^2 = n / 2; d(s^2/sigma^2)/dkappa = 2
k_sd = ((sd_n - 1.0) * w_sd).sum(axis=1) / w_sd.sum()
k_var = ((s2_unb - 1.0) * 2.0 * w_var).sum(axis=1) / (4.0 * w_var).sum()
k_sdu = ((np.sqrt(s2_unb) - 1.0) * w_sd).sum(axis=1) / w_sd.sum()
err = 1.0 / math.sqrt(w_sd.sum())
print("  total entries %d; predicted bias of the sd version: -0.75 * bins / sum(n) = %.5f = %.2f errors" % (
    mean_n.sum(), -0.75 * nb / mean_n.sum(), -0.75 * nb / mean_n.sum() / err))
for label, k in (("sd, divisor n", k_sd), ("variance, divisor n-1", k_var), ("sd, divisor n-1 (sqrt of unbiased variance)", k_sdu)):
    print("  %-44s mean pull %+.3f (error %.3f)  width %.3f  (sd of kappa-hat %.5f, forecast %.5f)" % (
        label, k.mean() / err, 1 / math.sqrt(reps), k.std() / err, k.std(), err))
print("  information: both versions have the same forecast error by the delta method (J and C transform together);")
print("  the widths above show it holds at these bin sizes.")

# ----------------------------------------------------------------------------- (g) ten disjoint parts, one model
print()
print("== (g) criterion 5: ten disjoint parts against ONE model made from the generator level of the same pairs ==")
print("statistic: a mean.  pair i: generator value g_i (variance vb), data g_i + e_i (variance vw), model 16 draws g_i + e_ik")


def crit5(vb, vw, per_part_model, reps=4000, n_part=2000):
    npairs = 10 * n_part
    tvals, ratio = np.empty(reps), np.empty(reps)
    for r in range(reps):
        g = rng.normal(0.0, math.sqrt(vb), npairs) if vb > 0 else np.zeros(npairs)
        x = g + rng.normal(0.0, math.sqrt(vw), npairs)
        md = g[:, None] + rng.normal(0.0, math.sqrt(vw), (npairs, 16))
        single = md.mean(axis=0)                             # the 16 single-draw statistics
        part = x.reshape(10, n_part).mean(axis=1)
        if per_part_model:
            th = part - md.reshape(10, n_part, 16).mean(axis=(1, 2))
            err = th.std(ddof=1) / math.sqrt(10)
        else:
            th = part - md.mean()
            err = math.sqrt(th.var(ddof=1) / 10 + single.var(ddof=1) / 16)
        tvals[r] = th.mean() / err
        ratio[r] = err
    return tvals, ratio


for label, vb, vw in (("c, s like: no generator part", 0.0, 1.0), ("A like: draws are 0.32 of the variance", 2.1, 1.0),
                      ("d like: draws are 0.10 of the variance", 9.0, 1.0)):
    for ppm in (False, True):
        t, e = crit5(vb, vw, ppm)
        print("  %-40s %-28s sd of (mean / error) = %.3f   |t| > 5.83: %d of %d   (a t with 9 d.o.f. has sd 1.134)" % (
            label, "model of each part's own pairs" if ppm else "one model, as written", t.std(), np.count_nonzero(np.abs(t) > 5.83), t.size))
print("  with one model the stated error is too large by 1 / (sd above / 1.134): the 5.83 line sits that much further out.")

# ----------------------------------------------------------------------------- (f) empirical p-value and the 90 per cent
print()
print("== (f) chi2 of a fit weighted by C when the model adds r C; lambda = 133.9 chosen for a chi2 with 924 d.o.f. ==")
nstat, npar, lam = 936, 12, 133.9
jq, _ = np.linalg.qr(rng.standard_normal((nstat, npar)))     # whitened derivatives, orthonormal
dirv = rng.standard_normal(nstat)
dirv -= jq @ (jq.T @ dirv)
dirv *= math.sqrt(lam) / np.linalg.norm(dirv)                # noise-free residual after the fit has chi2 = lambda


def chi2_set(rvec, shift, size):
    u = rng.standard_normal((size, nstat)) * np.sqrt(1.0 + rvec) + shift
    u -= (u @ jq) @ jq.T
    return (u ** 2).sum(axis=1)


half = rng.uniform(size=nstat) < 0.5
for label, r_a, r_b in (("no model noise", 0.0, 0.0), ("model/data variance 0.06 everywhere", 0.06, 0.06),
                        ("0.47 (half) and 0.03 (half)", 0.47, 0.03), ("0.47 everywhere", 0.47, 0.47),
                        ("1.0 (half) and 0.47 (half)", 1.0, 0.47), ("2.0 (half) and 0.47 (half)", 2.0, 0.47)):
    rvec = np.where(half, r_a, r_b)
    ref = np.sort(chi2_set(rvec, 0.0, 2600))
    alt = chi2_set(rvec, dirv, 20000)
    p = 1.0 - np.searchsorted(ref, alt, side="left") / ref.size      # fraction of the reference not below
    det = float(np.mean(p < 0.05))
    med_fail = float(stats.binom.cdf(25, 50, det))                    # median of 50 at or above 0.05: at most 25 detected
    # the lambda that would give 90 per cent against this reference: scale found by bisection
    lo, hi = 0.5, 6.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        a2 = chi2_set(rvec, dirv * math.sqrt(mid), 6000)
        if np.mean(1.0 - np.searchsorted(ref, a2, side="left") / ref.size < 0.05) < 0.90:
            lo = mid
        else:
            hi = mid
    print("  %-36s reference mean %.0f sd %.1f (chi2 924: 924, 43.0)  detection at lambda 133.9: %.3f  P(median p of 50 >= 0.05) = %.1e  lambda for 90%%: %.0f" % (
        label, ref.mean(), ref.std(), det, med_fail, lam * 0.5 * (lo + hi)))
