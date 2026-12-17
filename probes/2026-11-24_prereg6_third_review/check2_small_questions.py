# -*- coding: utf-8 -*-
"""Third independent review of section 6: check 2.  Reviewer's check, not a result.  Reads only.

a. Shape of the 200 model shifts delta theta (kurtosis): is "10 per cent on a variance from 200 models" right?
b. The run beyond the prior (kappa at 5 prior widths, 5 pseudo-experiments): pulls, recomputed errors.
c. Criterion 3, toy: the variance statistic of a model at kappa against at zero (how V_m scales with kappa).
d. Criterion 4: probability that a correct procedure fails "judged if 0.10|theta*| >= 3e, pass if |D - m| <= 0.10|theta*| + e".
e. numpy seed lists: do [.., 5] and [.., 5, 0, 0] give the same stream?
f. Criterion 1: how often a procedure that leaves V_m out passes the count lines, per parameter and pooled.
g. Zero-injection runs: N pbar^T R^-1 pbar per batch of 25 and its lower-tail probability.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats as sps

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(os.path.dirname(HERE), "2026-11-22_g3_fit_sandbox", "parts3")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
M_NOM = {"Z": 91.1876, "J": 3.0969}
out = {"note": "reviewer's check (third review of section 6), not a result"}


def stats(sm, res):
    w, n = sm[..., 0], sm[..., 9]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = sm[..., 1] / w
        v = sm[..., 2] / w - mu ** 2
        return np.stack([mu + M_NOM[res], v * n / (n - 1.0), sm[..., 5] / w], axis=-1)


def flat(a, used):
    return a[..., used, :].reshape(a.shape[:-2] + (-1,))


# ---- a. shape of the model shifts
vz, vj = [], []
for p in sorted(glob.glob(os.path.join(PARTS, "vm_*.npz"))):
    with np.load(p) as f:
        vz.append(f["Z"])
        vj.append(f["J"])
vm = {"Z": np.concatenate(vz), "J": np.concatenate(vj)}
for name in ("K", "S"):
    with np.load(os.path.join(PARTS, "config_%s.npz" % name)) as f:
        c = {k: f[k] for k in f.files}
    ms = np.concatenate([flat(stats(vm[r], r), c["used_" + r]) for r in ("Z", "J")], axis=1)
    dth = (ms - ms.mean(axis=0)) @ np.linalg.inv(c["C"]) @ c["J"] @ c["Ainv"]
    kurt = sps.kurtosis(dth, axis=0, fisher=False)
    relerr = np.sqrt((kurt - 1.0) / dth.shape[0])
    out["model_shift_kurtosis_" + name] = kurt.tolist()
    out["relative_error_of_V_m_diagonal_" + name] = relerr.tolist()
    print(name, "kurtosis of delta theta over 200 models  ", " ".join("%.2f" % x for x in kurt))
    print(name, "relative error of the variance (1 sd)    ", " ".join("%.3f" % x for x in relerr))
    share = np.diag(c["V_m"]) / np.diag(c["V_tot"])
    print(name, "V_m / V_tot                              ", " ".join("%.2f" % x for x in share))
    print(name, "relative error of sqrt(V_tot) from V_m   ", " ".join("%.3f" % x for x in 0.5 * share * relerr))
    out["relative_error_of_sqrt_V_tot_" + name] = (0.5 * share * relerr).tolist()
    # the share of the J/psi statistics in the model shift of each parameter
    nz = 3 * int(c["used_Z"].sum())
    G = np.linalg.inv(c["C"]) @ c["J"] @ c["Ainv"]
    dz, dj = (ms - ms.mean(axis=0))[:, :nz] @ G[:nz], (ms - ms.mean(axis=0))[:, nz:] @ G[nz:]
    print(name, "V_m from the J/psi statistics alone / V_m", " ".join("%.2f" % x for x in dj.var(axis=0, ddof=1) / dth.var(axis=0, ddof=1)))
    out["V_m_share_from_Jpsi_statistics_" + name] = (dj.var(axis=0, ddof=1) / dth.var(axis=0, ddof=1)).tolist()

# ---- b. beyond the prior
with np.load(os.path.join(PARTS, "pe_K_kappa5_000_005.npz")) as f:
    r = {k: f[k] for k in f.files}
pull = (r["theta_hat"] - r["m"]) / r["err"]
print("\nkappa at 5 prior widths, 5 pseudo-experiments")
for i in (1, 7):
    print(" ", NAMES[i], "pulls", np.round(pull[:, i], 2).tolist(), "mean %.2f sd %.2f" % (pull[:, i].mean(), pull[:, i].std(ddof=1)),
          "| err at zero %.4f, recomputed %.4f to %.4f" % (r["err0"][i], r["err"][:, i].min(), r["err"][:, i].max()),
          "| sd of theta_hat %.4f" % r["theta_hat"][:, i].std(ddof=1), "| theta_hat - m:", np.round(r["theta_hat"][:, i] - r["m"][i], 4).tolist())
out["kappa5"] = {"pull_kappa_g0": pull[:, 1].tolist(), "pull_kappa_g1": pull[:, 7].tolist(), "err0": r["err0"].tolist(),
                 "err_recomputed_first": r["err"][0].tolist(), "m": r["m"].tolist(), "theta_star": r["theta_star"].tolist(),
                 "sd_theta_hat": r["theta_hat"].std(axis=0, ddof=1).tolist(), "m_info": json.loads(str(r["m_info"]))}
print("  all twelve: sd of pull", np.round(pull.std(axis=0, ddof=1), 2).tolist())
print("  all twelve: mean pull ", np.round(pull.mean(axis=0), 2).tolist())
print("  m_info", str(r["m_info"])[:160])

# ---- c. toy for criterion 3: a bin whose variance is all resolution.  Model of n_m entries, kappa applied.
rng = np.random.default_rng(20261124)
n_m, reps, kap = 4000, 4000, 0.75
x = rng.standard_normal((reps, n_m))
v0 = x.var(axis=1, ddof=1)                       # variance statistic of the model at kappa = 0
vk = ((1 + kap) * x).var(axis=1, ddof=1)         # at kappa
J0, Jk = 2.0, 2.0 * (1 + kap)                    # d variance / d kappa at 0 and at kappa
true_sd = vk.std() / Jk                          # model shift of kappa when the model is evaluated at kappa
text_sd = v0.std() / Jk                          # 6.3 item 5: J at theta_1, the 200 models at zero
print("\ntoy, resolution-only bin: sd of the model shift at kappa = %.2f: true %.5f; with S_r(0) and J(theta_1) %.5f; ratio %.2f (= (1 + kappa)^2 = %.2f)"
      % (kap, true_sd, text_sd, true_sd / text_sd, (1 + kap) ** 2))
out["toy_criterion3_ratio"] = float(true_sd / text_sd)
with np.load(os.path.join(PARTS, "config_K.npz")) as f:
    VK = {k: f[k] for k in ("V_stat", "V_m", "V_tot")}
for share_scale in (1.0, (1 + kap) ** 2, (1 + kap) ** 4):
    # pull width if the true V_m is share_scale times what the recomputation gives, V_m / V_stat as at zero for kappa_g0
    ratio = VK["V_m"][1, 1] / VK["V_stat"][1, 1]
    width = np.sqrt((1 + share_scale * ratio) / (1 + ratio))
    fail = 2 * sps.norm.sf(0.60 * np.sqrt(50) / width)
    print("  if the true V_m is %.1f times the computed one (V_m / V_stat = %.2f as for kappa_g0 at zero): pull width %.2f, a correct fit fails |mean| <= 0.60 with probability %.2g"
          % (share_scale, ratio, width, fail))

# ---- d. criterion 4
print("\ncriterion 4, a correct procedure (D - m ~ N(0, s^2), e from ten values): probability of 'judged and failed'")
rng = np.random.default_rng(20261125)
worst = 0.0
for tau in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):          # 0.10 |theta*| in units of the true standard error of D
    d = rng.standard_normal((2000000, 10))
    D, e = d.mean(axis=1), d.std(axis=1, ddof=1) / np.sqrt(10.0)
    s = 1 / np.sqrt(10.0)
    judged = tau * s >= 3 * e
    fail = judged & (np.abs(D) > tau * s + e)
    worst = max(worst, fail.mean())
    print("  0.10|theta*| = %.1f standard errors: judged %.3f, judged and failed %.2e" % (tau, judged.mean(), fail.mean()))
out["criterion4_worst_false_failure_per_item"] = float(worst)

# ---- e. seed lists
a = np.random.default_rng([73600000, 3, 1, 0, 5]).random(3)
b = np.random.default_rng([73600000, 3, 1, 0, 5, 0, 0]).random(3)
c2 = np.random.default_rng([73520000, 7, 0, 5]).random(3)
d2 = np.random.default_rng([73520000, 7, 0, 5, 0, 0]).random(3)
e2 = np.random.default_rng([1, 5]).random(3)
f2 = np.random.default_rng([1, 5, 0, 0]).random(3)
print("\nseed lists: [.., 5] against [.., 5, 0, 0] identical?  five long: %s; four long: %s; two long: %s"
      % (np.array_equal(a, b), np.array_equal(c2, d2), np.array_equal(e2, f2)))
out["seed_lists_identical"] = {"len5": bool(np.array_equal(a, b)), "len4": bool(np.array_equal(c2, d2)), "len2": bool(np.array_equal(e2, f2))}

# ---- f. criterion 1 against a procedure that leaves V_m out
print("\na procedure that leaves V_m out: pull width = sqrt(V_tot / V_stat); probability to pass the two count lines of 200")
ratio = np.sqrt(np.diag(VK["V_tot"]) / np.diag(VK["V_stat"]))
p_pool = []
for i, w in enumerate(ratio):
    p1, p2 = 1 - 2 * sps.norm.sf(1 / w), 1 - 2 * sps.norm.sf(1.96 / w)
    ok1 = sps.binom.cdf(163, 200, p1) - sps.binom.cdf(107, 200, p1)
    ok2 = sps.binom.sf(174, 200, p2)
    p_pool.append(p1)
    print("  %-9s width %.2f: within 1 passes %.3f, within 1.96 passes %.3f" % (NAMES[i], w, ok1, ok2))
n_pool, p0 = 2400, 0.6827
zline = sps.norm.isf(0.003 / 133 / 2)
lo = int(np.ceil(n_pool * p0 - zline * np.sqrt(n_pool * p0 * (1 - p0))))
exp_wrong = n_pool * float(np.mean(p_pool))
print("  pooled over the 12 x 200 pulls of the injected parameters: line at least %d within 1 (expected %.0f); a procedure without V_m expects %.0f, %.1f sd of the count below the line"
      % (lo, n_pool * p0, exp_wrong, (lo - exp_wrong) / np.sqrt(n_pool * 0.62 * 0.38)))
out["pooled_width_test"] = {"line_low": lo, "expected_without_V_m": exp_wrong}

# ---- g. zero-injection runs
for run, cfgname in (("K_zero", "K"), ("S_zero", "S")):
    with np.load(os.path.join(PARTS, "config_%s.npz" % cfgname)) as f:
        V = f["V_tot"]
    th = []
    for p in sorted(glob.glob(os.path.join(PARTS, "pe_%s_*.npz" % run))):
        with np.load(p) as f:
            th.append(f["theta_hat"])
    th = np.concatenate(th)
    d = np.sqrt(np.diag(V))
    R = V / np.outer(d, d)
    pull = th / d
    q = float(len(pull) * pull.mean(axis=0) @ np.linalg.solve(R, pull.mean(axis=0)))
    emp = np.cov(pull.T, ddof=1)
    # the same quantity with the empirical covariance of the pulls in place of R (Hotelling), and the average
    # of the squared Mahalanobis distance of single pulls (should be 12)
    maha = np.einsum("ij,jk,ik->i", pull, np.linalg.inv(R), pull)
    print("\n%s: n %d, N pbar R^-1 pbar = %.2f (probability of a smaller value %.3f); mean squared distance of single pulls %.2f +- %.2f (12 expected)"
          % (run, len(pull), q, sps.chi2.cdf(q, 12), maha.mean(), maha.std(ddof=1) / np.sqrt(len(pull))))
    out["zero_" + run] = {"n": int(len(pull)), "stat": q, "lower_tail": float(sps.chi2.cdf(q, 12)), "mean_sq_distance": float(maha.mean())}

with open(os.path.join(HERE, "check2_output.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
