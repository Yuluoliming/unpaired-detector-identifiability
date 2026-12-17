# Second independent review of section 6: a synthetic linear world to test the formulas of 6.3 and 6.4.
# Linear statistics, Gaussian prior centred at zero, noisy model statistics, noisy derivative matrix.
# Self-contained (numpy).  No project code, no data.  ASCII output.
#
# World:  S_true(theta) = S0 + Jt theta.   data: S_obs = S_true(theta*) + e_d,  e_d ~ N(0, C), C diagonal.
# A model sample k:  S_k(theta) = S0 + e_k + (Jt + dJ_k) theta,  e_k ~ N(0, r C),  dJ_k[:, p] ~ N(0, tau_p C).
# The reference model gives J = Jt + dJ_ref (and C).  T = E[dJ^T C^-1 dJ] = diag(tau_p N).
# Fit of 6.3: first step with (F + P^-1)^-1, then S re-evaluated at theta_k with J kept, stop when every move is
# below 0.1 sqrt(V_tot), at most 5 fits.
import math
import numpy as np

rng = np.random.default_rng(20261123)
N, NP = 300, 5
NAMES = ("p0 rho~0.10", "p1 rho~0.70", "p2 rho~0.995", "p3 corr,det", "p4 corr,part")


def make_world(share):
    c = np.exp(rng.uniform(-1.0, 1.0, N))                     # diagonal of C
    q, _ = np.linalg.qr(rng.standard_normal((N, NP)))
    f = np.array([10.0, 1.02, 0.10, 10.0, 3.0])
    jw = np.empty((N, NP))
    jw[:, 0], jw[:, 1], jw[:, 2], jw[:, 3] = f[0] * q[:, 0], f[1] * q[:, 1], f[2] * q[:, 2], f[3] * q[:, 3]
    jw[:, 4] = f[4] * (0.9 * q[:, 3] + math.sqrt(1 - 0.81) * q[:, 4])
    jt = jw * np.sqrt(c)[:, None]
    ft = jt.T @ (jt / c[:, None])
    tau = share * np.diag(ft) / N                              # every parameter has the same noise share
    r = np.where(rng.uniform(size=N) < 0.5, 0.6, 0.05)        # model variance over data variance, per statistic
    return {"c": c, "jt": jt, "ft": ft, "tau": tau, "r": r}


def fit(w, j, a_step, s_obs, e_mod, dj_mod, vtot_sd, theta0=None):
    """Batch fit.  s_obs (B, N) minus S0;  model k: S_k(theta) - S0 = e_mod[k] + (jt + dj_mod[k]) theta."""
    c = w["c"]
    jc = j / c[:, None]                                        # C^-1 J
    b = s_obs.shape[0]
    theta = np.zeros((b, NP))
    done = np.zeros(b, dtype=bool)
    nfit = np.zeros(b, dtype=int)
    for it in range(5):
        s_mod = e_mod + np.einsum("bnp,bp->bn", w["jt"][None] + dj_mod, theta)
        grad = (s_obs - s_mod) @ jc - theta                    # prior covariance = identity
        step = np.linalg.solve(a_step, grad.T).T
        step[done] = 0.0
        theta = theta + step
        nfit[~done] += 1
        if it > 0:
            done |= (np.abs(step) < 0.1 * vtot_sd).all(axis=1)
        if done.all():
            break
    return theta, nfit, done


def one_reference(w, share, tfac=1.0, same_model=False, common_model=False, b=2000, inj=None, own_noise=True):
    c, jt, tau, r = w["c"], w["jt"], w["tau"], w["r"]
    sc = np.sqrt(c)
    dj_ref = rng.standard_normal((N, NP)) * sc[:, None] * np.sqrt(tau)[None]
    e_ref = rng.standard_normal(N) * sc * np.sqrt(r)
    j = jt + dj_ref
    jc = j / c[:, None]
    f = j.T @ jc
    t = np.diag(tau * N) * tfac
    a = f - t + np.eye(NP)
    ainv = np.linalg.inv(a)
    a_step = f + np.eye(NP)
    v_stat = ainv @ f @ ainv
    # V_m from 200 independent models at theta = 0
    e200 = rng.standard_normal((200, N)) * sc * np.sqrt(r)
    dth = (e200 - e200.mean(axis=0)) @ jc @ ainv.T
    v_m = dth.T @ dth / 199.0
    v_tot = v_stat + v_m
    sd = np.sqrt(np.diag(v_tot))
    post_sd = np.sqrt(np.diag(np.linalg.inv(a_step)))
    deliv = np.sqrt(np.diag(v_tot + ainv @ ainv))
    theta_star = np.zeros(NP) if inj is None else inj * np.where(np.arange(NP) == 2, 1.0, sd)
    # expected centres
    m_lin = ainv @ (f - t) @ theta_star
    m_op, _, _ = fit(w, j, a_step, (e_ref + j @ theta_star)[None], e_ref[None], dj_ref[None], sd)   # reference on both sides
    m_op = m_op[0]
    g = jc.T @ jt
    m_true = np.linalg.solve(g + np.eye(NP), g @ theta_star)
    # pseudo-experiments
    s_obs = jt @ theta_star + rng.standard_normal((b, N)) * sc
    if same_model:
        e_mod, dj_mod = np.broadcast_to(e_ref, (b, N)), np.broadcast_to(dj_ref, (b, N, NP))
        m_true = np.linalg.solve(a_step, g @ theta_star)
    elif common_model:
        e1 = rng.standard_normal(N) * sc * np.sqrt(r)
        d1 = rng.standard_normal((N, NP)) * sc[:, None] * np.sqrt(tau)[None]
        e_mod, dj_mod = np.broadcast_to(e1, (b, N)), np.broadcast_to(d1, (b, N, NP))
    else:
        e_mod = rng.standard_normal((b, N)) * sc * np.sqrt(r)
        dj_mod = rng.standard_normal((b, N, NP)) * sc[None, :, None] * np.sqrt(tau)[None, None]
    th, nfit, done = fit(w, j, a_step, s_obs, e_mod, dj_mod, sd)
    return {"th": th, "sd": sd, "post_sd": post_sd, "deliv": deliv, "m_lin": m_lin, "m_op": m_op, "m_true": m_true,
            "theta_star": theta_star, "nfit": nfit, "done": done, "vm_share": np.diag(v_m) / np.diag(v_tot),
            "rho_plain": post_sd, "f": f, "t": t}


def summarize(title, runs):
    print(title)
    pw = np.array([((x["th"] - x["m_op"]) / x["sd"]).std(axis=0, ddof=1) for x in runs])
    pw_old = np.array([((x["th"] - x["m_op"]) / x["post_sd"]).std(axis=0, ddof=1) for x in runs])
    mp_op = np.array([((x["th"] - x["m_op"]) / x["sd"]).mean(axis=0) for x in runs])
    mp_lin = np.array([((x["th"] - x["m_lin"]) / x["sd"]).mean(axis=0) for x in runs])
    mp_true = np.array([((x["th"] - x["m_true"]) / x["sd"]).mean(axis=0) for x in runs])
    c68 = np.array([(np.abs((x["th"] - x["m_op"]) / x["sd"]) <= 1.0).mean(axis=0) for x in runs])
    b = runs[0]["th"].shape[0]
    print("  %-14s %8s %8s %8s | %9s %9s %9s | %7s %7s" % (
        "parameter", "width", "(range)", "old def", "mean-m_op", "mean-mlin", "mean-true", "cov68", "Vm/Vtot"))
    for p in range(NP):
        print("  %-14s %8.3f %4.2f-%4.2f %8.3f | %+9.3f %+9.3f %+9.3f | %7.3f %7.2f" % (
            NAMES[p], pw[:, p].mean(), pw[:, p].min(), pw[:, p].max(), pw_old[:, p].mean(),
            mp_op[:, p].mean(), mp_lin[:, p].mean(), mp_true[:, p].mean(), c68[:, p].mean(),
            np.mean([x["vm_share"][p] for x in runs])))
    print("  (error of a mean pull over %d references x %d fits: %.3f; spread of the per-reference mean about its average: %s)" % (
        len(runs), b, 1 / math.sqrt(len(runs) * b),
        " ".join("%.3f" % v for v in mp_op.std(axis=0, ddof=1))))
    nf = np.concatenate([x["nfit"] for x in runs])
    dn = np.concatenate([x["done"] for x in runs])
    print("  fits per pseudo-experiment: mean %.2f, not converged %d of %d" % (nf.mean(), np.count_nonzero(~dn), dn.size))
    print("  rho from the delivered error: %s" % " ".join("%.3f" % v for v in np.mean([x["deliv"] for x in runs], axis=0)))


NREF = 30
share = 0.05
w = make_world(share)
print("noise share of J in F (T/F_true) = %.2f for every parameter; statistics %d; model/data variance per statistic 0.6 or 0.05" % (share, N))
print()

summarize("A. zero injection; every pseudo-experiment draws its own model (text of 6.2, 6.4)",
          [one_reference(w, share) for _ in range(NREF)])
print()
inj = np.array([3.0, 3.0, 1.0, 3.0, -3.0])
summarize("B. injection (+3, +3, +1 prior for p2, +3, -3 errors); own model",
          [one_reference(w, share, inj=inj) for _ in range(NREF)])
print()
inj10 = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
summarize("C. p0 at +10 errors; own model (S evaluated by a sample independent of the one that gave J)",
          [one_reference(w, share, inj=inj10) for _ in range(NREF)])
print()
summarize("D. p0 at +10 errors; S evaluated by the SAME sample that gave J (one model for value and derivative)",
          [one_reference(w, share, inj=inj10, same_model=True) for _ in range(NREF)])
print("  expected in D for p0: mean pull about m_op = -share*(1-rho^2)*10 = %.2f; 'mean-true' uses (F+P^-1)^-1 G theta*" % (-share * 0.99 * 10))
print()
summarize("E. zero injection; T over-subtracted three times (jackknife over pairs when the truth is the pool itself)",
          [one_reference(w, share, tfac=3.0) for _ in range(NREF)])
print()
runs = [one_reference(w, share, common_model=True, b=200) for _ in range(300)]
mp = np.array([((x["th"] - x["m_op"]) / x["sd"]).mean(axis=0) for x in runs])
print("F. zero injection; ONE model shared by 200 pseudo-experiments (the previous design); 300 repetitions")
print("  sd of the mean of 200 pooled pulls: %s   (independent pulls would give 0.071; line 0.28)" % " ".join("%.3f" % v for v in mp.std(axis=0, ddof=1)))
print("  fraction of repetitions with |mean pull| > 0.28: %s" % " ".join("%.2f" % v for v in (np.abs(mp) > 0.28).mean(axis=0)))
runs = [one_reference(w, share, b=200) for _ in range(300)]
mp = np.array([((x["th"] - x["m_op"]) / x["sd"]).mean(axis=0) for x in runs])
print("  same with its own model per pseudo-experiment: sd %s; fraction beyond 0.28: %s" % (
    " ".join("%.3f" % v for v in mp.std(axis=0, ddof=1)), " ".join("%.3f" % v for v in (np.abs(mp) > 0.28).mean(axis=0))))
print()

print("G. cost of leaving the model noise out of the weights (analytic, true J, no prior)")
for label, r_hi, r_lo in (("G3-like: model/data variance 0.6 or 0.05", 0.6, 0.05), ("0.47 or 0.03", 0.47, 0.03),
                          ("data-stage-like: 6.3 or 0.4", 6.3, 0.4), ("uniform 0.5", 0.5, 0.5)):
    r = np.where(w["r"] > 0.3, r_hi, r_lo)
    c, jt = w["c"], w["jt"]
    f0 = jt.T @ (jt / c[:, None])
    mid = jt.T @ (jt * ((1 + r) / c)[:, None])
    v_unw = np.linalg.inv(f0) @ mid @ np.linalg.inv(f0)
    v_opt = np.linalg.inv(jt.T @ (jt / (c * (1 + r))[:, None]))
    print("  %-42s error(unweighted)/error(optimal): %s" % (label, " ".join("%.3f" % v for v in np.sqrt(np.diag(v_unw) / np.diag(v_opt)))))
