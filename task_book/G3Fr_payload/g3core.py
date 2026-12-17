# -*- coding: utf-8 -*-
"""g3core -- what the formal injection test (G3) adds to the libraries g3fit.py, g3fit2.py, g3fit3.py and
g3fit3_gpu.py, which are used as they are (the fit itself was compared with an independent second
implementation on 2026-11-27).  Functions and constants only; the driver g3.py holds the steps and the paths.

Text in force: task_book/PREREG_v1_SECTIONS_2_TO_6_FROZEN_2026-11-26.md (sections 6.1 to 6.6) with the
clarifications K1 to K7 of 2026-11-27.  Where this file departs from the third sandbox:
  - the expected centre m is iterated to 1e-3 sqrt(V_tot), at most 15 fits, and the run stops when it is not
    reached (6.4), with deviation D1 of 2026-11-27 (below);
  - every fit can recompute J, J2 and C once at theta_1 (6.3 item 4); the reference models are built on first use;
  - known answers 0(c) (iteration to 1e-8, root to 1e-12) and 0(d) (the twelve diagonal ratios) as written;
  - the merged count of criterion 1; the tail form (c) with the measured amplitude and the search for the
    amplitude that shifts a parameter by two errors; the three tiers of section 5.

Deviation D1 (2026-11-27, decided by Ziqing after the first formal run stopped in step CEN; record:
task_book/OTUS_PROJECT_G3_DEVIATION_D1_CENTRE_AS_THE_MIDPOINT_OF_A_TWO_POINT_CYCLE_2026-11-27.md).  The model is a
finite set of entries, so its statistics are step functions of the parameters; when the fixed point of the
iteration lies on a step, the iteration alternates between the two sides and the moves never fall below 1e-3.
A centre that reaches 1e-3 in 15 fits is computed exactly as before.  One that does not is examined: when the
points two fits apart agree to 1e-3 sqrt(V_tot) (the frozen tolerance, applied to the pair of fits) and half
the distance between the last two points is at most 0.1 / sqrt(200) sqrt(V_tot) in every parameter (one tenth
of the statistical error of the mean of 200 pulls), the centre is the midpoint of the last two points and the
half distance is stored.  In every other case the run stops as the frozen text says.
"""
import math

import numpy as np
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sps

import g3fit as G
import g3fit3 as G3
import g3fit3_gpu as GG

# lines of 6.6 as the frozen text gives them
LINES = {200: {"mean": 0.30, "in1": (108, 163), "in196": 175}, 50: {"mean": 0.60, "in1": (20, 47), "in196": 39}}
MERGED_IN1 = (1541, 1734)
LIM_0E = 29.8
LIM_C5 = 5.68
TIER_DATA, TIER_PRIOR = 0.316, 0.949
VM_RATIO = (0.67, 1.41)
N_DATA = {"Z": 5138589, "J": 1935573}
T_GRID_C = (0.3, 1.0, 2.0, 5.0, 12.0, 30.0)
CENTRE_TOL = 1.0e-3                                  # 6.4
HALF_DISTANCE_LIMIT = 0.1 / math.sqrt(200.0)         # deviation D1: 0.00707
MIDPOINTS = []                                       # deviation D1: one entry for every centre taken as a midpoint


# ----------------------------------------------------------------------------- known answers 0(a) to 0(d)
def known_answers(seed):
    """0(a) to 0(d) of 6.6 on artificial statistics; items {got, limit, pass}.  Needs no data."""
    rng = np.random.default_rng(seed)
    n, k, out = 120, 12, {}
    J = rng.standard_normal((n, k))
    B = rng.standard_normal((n // 3, 3, 3))
    C = sla.block_diag(*[b @ b.T / 3.0 + 0.5 * np.eye(3) for b in B])
    Ci, S0 = np.linalg.inv(C), rng.standard_normal(n)
    sig = np.exp(rng.uniform(-1.0, 1.0, k))
    th = 0.5 * sig * rng.standard_normal(k)
    one = np.ones(k)
    linear = lambda t: S0 + J @ t
    a = G3.fit3(linear(th), linear, J, C, np.full(k, np.inf), one)
    d = float(np.max(np.abs(a["theta_hat"] - th) / np.abs(th)))
    out["0a_linear_statistics_recover_the_injection"] = {"got": d, "limit": 1e-8, "pass": bool(d <= 1e-8)}
    b = G3.fit3(linear(th), linear, J, C, sig, one)
    Sig = np.linalg.inv(J.T @ Ci @ J + np.diag(1.0 / sig ** 2))
    d = float(np.max(np.abs((th - b["theta_hat"]) - Sig @ (th / sig ** 2)) / np.abs(th)))
    out["0b_shrinkage_by_the_prior"] = {"got": d, "limit": 1e-8, "pass": bool(d <= 1e-8)}
    H = 0.02 * rng.standard_normal((n, k, k))
    H = H + H.transpose(0, 2, 1)
    quad = lambda t: S0 + J @ t + 0.5 * np.einsum("ijk,j,k->i", H, t, t)
    err, obs = np.sqrt(np.diag(Sig)), quad(th)
    c5 = G3.fit3(obs, quad, J, C, sig, err)
    out["0c_stops_within_5_fits"] = {"got": int(c5["n_fits"]), "limit": 5, "pass": bool(c5["converged"] and c5["n_fits"] <= 5)}
    cm = G3.fit3(obs, quad, J, C, sig, err, max_fits=200, tol=1e-8)
    root = sopt.root(lambda t: J.T @ Ci @ (obs - quad(t)) - t / sig ** 2, np.zeros(k), tol=1e-12)
    d = float(np.max(np.abs(cm["theta_hat"] - root.x) / err))
    out["0c_fixed_point_equals_the_root"] = {"got": d, "limit": 1e-6, "fits": int(cm["n_fits"]),
                                             "pass": bool(root.success and cm["converged"] and d <= 1e-6)}
    n_d, n_m, sd = 400, 900, rng.uniform(0.5, 2.0, n)
    Cs, Cm = np.diag(sd ** 2 / n_d), np.diag(sd ** 2 / n_m)
    ms = np.array([rng.standard_normal((n_m, n)).mean(axis=0) * sd + S0 for _ in range(200)])
    al = G3.algebra(J, J + 0.0, Cs, sig, ms)
    Gm = al["Ainv"] @ J.T @ np.linalg.inv(Cs)
    ratio = np.diag(al["V_m"]) / np.diag(Gm @ Cm @ Gm.T)
    out["0d_V_m_of_200_models"] = {"got": ratio, "limit": list(VM_RATIO),
                                   "pass": bool(np.all((ratio >= VM_RATIO[0]) & (ratio <= VM_RATIO[1])))}
    return out


def lines_as_computed():
    """The lines of 6.6 recomputed from their rule (133 tests at 99.7 per cent together), beside the numbers
    of the frozen text; the frozen numbers are the ones used."""
    a = 0.003 / 133.0 / 2.0
    out = {"per_test_probability": 0.003 / 133.0, "z": float(sps.norm.isf(a))}
    for n in (200, 50):
        out[str(n)] = {"mean": float(sps.norm.isf(a) / math.sqrt(n)),
                       "in1": [int(sps.binom.ppf(a, n, 0.6827)), int(sps.binom.isf(a, n, 0.6827))],
                       "in196": int(sps.binom.ppf(a, n, 0.95)), "frozen": LINES[n]}
    out["merged_2400"] = {"in1": [int(sps.binom.ppf(a, 2400, 0.6827)), int(sps.binom.isf(a, 2400, 0.6827))], "frozen": list(MERGED_IN1)}
    return out


# ----------------------------------------------------------------------------- configurations
def ref_read_all(ref, which, n_d):
    return {res: G3.ref_read(ref, res, n_d[res]) for res in which}


def build_cfg(which, n_d, r1, r2, sig, vm, used=None):
    """One configuration (6.1, 6.4): table of bins, C, J, J2 and the matrices.  vm: {res: sums (models, bins,
    N_S)} of independent models at theta = 0, or None (then no V_m, V_tot and errors)."""
    a1, a2 = ref_read_all(r1, which, n_d), ref_read_all(r2, which, n_d)
    used = G3.table(which, a1, a2) if used is None else used
    C = G3.covariance3(used, a1)
    J, J2 = G.flat({r: a1[r]["jac"] for r in which}, used, 2), G.flat({r: a2[r]["jac"] for r in which}, used, 2)
    if not (np.isfinite(C).all() and np.isfinite(J).all() and np.isfinite(J2).all()):
        raise RuntimeError("J, J2 or C is not finite in a used bin")
    ms = None
    if vm is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ms = G.flat({r: G3.stats3(r, vm[r])[0] for r in which}, used)
        if not np.isfinite(ms).all():
            raise RuntimeError("a model of the V_m set has a statistic that is not finite")
    cfg = {"which": which, "n_d": {r: int(n_d[r]) for r in which}, "J": J, "J2": J2, "C": C, "prior": np.asarray(sig, dtype=np.float64)}
    cfg.update(G3.algebra(J, J2, C, sig, ms))
    for r in which:
        cfg["used_" + r] = used[r]
        cfg["expect_" + r] = a1[r]["expect"]
    cfg["used"] = used
    if ms is not None:
        cfg["err"] = np.sqrt(np.diag(cfg["V_tot"]))
    return cfg


def noise_part(cfg, r1):
    """T of 6.4 (the part of F made by the noise of J, fsh2's estimate over groups of pairs), the errors with
    F - T + P^-1 in the place of A, and the same read through g3fit.information / g3fit.forecast with the noise
    taken off once (the two code paths of known answer 0(f))."""
    used, Ci = cfg["used"], np.linalg.inv(cfg["C"])
    T, parts, off = 0.0, [], 0
    for r in used:
        nst = 3 * int(used[r].sum())
        dev = G.flat({r: G3.jac_dev(r1, r, "pairs")}, {r: used[r]}, 2)
        T = T + G3.t_matrix(dev, Ci[off:off + nst, off:off + nst])
        Jr, Cr = cfg["J"][off:off + nst], cfg["C"][off:off + nst, off:off + nst]
        parts.append(G.information(Jr, Cr, dev))
        off += nst
    F, Pinv = cfg["F"], cfg["Pinv"]
    mine = np.sqrt(np.diag(np.linalg.inv(F - T + Pinv)))
    theirs = np.asarray(G.forecast(parts, cfg["prior"], factor=1.0)["post_err"], dtype=np.float64)
    ev = np.linalg.eigvals(np.linalg.solve(F, T)).real
    return {"T_diag_over_F_diag": np.diag(T) / np.diag(F), "largest_eigenvalue_of_F_inv_T": float(ev.max()),
            "err_F_minus_T": mine, "err_fsh_path_noise_once": theirs, "ratio": mine / theirs}


def tiers(rho):
    return ["by data" if x <= TIER_DATA else ("back to prior" if x >= TIER_PRIOR else "partial") for x in rho]


def readings(cfg):
    """Numbers of the zeroth step for one configuration."""
    out = {"n_stat": int(cfg["J"].shape[0]), "nu": int(cfg["J"].shape[0] - 12),
           "bins": {r: int(cfg["used"][r].sum()) for r in cfg["used"]},
           "fewest_expected_pairs": {r: float(cfg["expect_" + r][cfg["used"][r]].min()) for r in cfg["used"]},
           "sqrt_V_stat": np.sqrt(np.diag(cfg["V_stat"])), "sqrt_V_m": np.sqrt(np.diag(cfg["V_m"])), "sqrt_V_tot": cfg["err"],
           "ratio_tot_over_stat": cfg["err"] / np.sqrt(np.diag(cfg["V_stat"])), "delivered": cfg["delivered"], "rho": cfg["rho"],
           "tier": tiers(cfg["rho"]), "data_only_error": np.sqrt(np.diag(np.linalg.inv(cfg["F"])))}
    ev = np.linalg.eigvalsh(0.5 * (cfg["A"] + cfg["A"].T))
    out["A_smallest_over_largest_eigenvalue"] = float(ev.min() / ev.max())
    return out


def tiers_with_scaled_prior(which, n_d, r1, r2, sig, vm, used, factor):
    c = build_cfg(which, n_d, r1, r2, np.asarray(sig) * factor, vm, used)
    return {"rho": c["rho"], "tier": tiers(c["rho"])}


def single_parameter_errors(cfg_z, names):
    """0(g): Z only, both groups moved together, one parameter free: 1 / sqrt(v^T F v), no prior, no V_m."""
    out = {}
    for kind in ("a", "kappa", "c"):
        v = np.array([1.0 if n.split("_")[0] == kind else 0.0 for n in names])
        out[kind] = float(1.0 / math.sqrt(v @ cfg_z["F"] @ v))
    return out


def information_without_jpsi(cfg, names):
    """6.7: V_stat of every parameter with and without the statistics of the J/psi; parameters whose
    information comes from the J/psi by more than a half."""
    nz = 3 * int(cfg["used"]["Z"].sum())
    J, J2, C = cfg["J"][:nz], cfg["J2"][:nz], cfg["C"][:nz, :nz]
    alg = G3.algebra(J, J2, C, cfg["prior"])
    with_j, without = np.diag(cfg["V_stat"]), np.diag(alg["V_stat"])
    share = 1.0 - np.diag(J.T @ np.linalg.solve(C, J)) / np.diag(cfg["F"])
    return {"V_stat_with": with_j, "V_stat_without": without, "share_of_F_from_jpsi": share,
            "more_than_half_from_jpsi": [n for n, s in zip(names, share) if s > 0.5]}


# ----------------------------------------------------------------------------- recomputation and the centre
def recompute_fn(cfg, get_refs, vm):
    """6.3 item 4 on the device: J, J2 and C at theta_1 from the two reference models (built on first use by
    get_refs() -> (models of the first reference, models of the second)), then V_tot with the same models."""
    def fn(theta1):
        used, which = cfg["used"], cfg["which"]
        refs = get_refs()
        a = [{}, {}]
        for res in which:
            for dst, mdl in zip(a, (refs[0][res], refs[1][res])):
                s0 = GG.model_sums(mdl, theta1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    st, cov = G3.stats3(res, s0)
                    jac = G3.jac_from(res, GG.plus_minus(mdl, theta1))
                dst[res] = {"jac": jac, "cov": cov, "stats": st,
                            "expect": float(cfg["n_d"][res]) * s0[:, 0] / (mdl["w_total"] * mdl["n_rep"])}
        C = G3.covariance3(used, a[0])
        J, J2 = G.flat({r: a[0][r]["jac"] for r in which}, used, 2), G.flat({r: a[1][r]["jac"] for r in which}, used, 2)
        if not (np.isfinite(C).all() and np.isfinite(J).all() and np.isfinite(J2).all()):
            raise RuntimeError("recomputed J or C not finite in a used bin (6.1 item 6): stop")
        with np.errstate(divide="ignore", invalid="ignore"):
            ms = G.flat({r: G3.stats3(r, vm[r])[0] for r in which}, used)
        alg = G3.algebra(J, J2, C, cfg["prior"], ms)
        fn.count += 1
        return J, C, np.sqrt(np.diag(alg["V_tot"]))
    fn.count = 0
    return fn


def centre(theta_star, stat2_fn, cfg, recompute=None, form_stats=None, label=""):
    """Expected centre m (6.4, K6): S_obs = S2(theta*) (or form_stats), the iteration of 6.3 with S2 as the model,
    J and C of the first reference model, carried to moves below 1e-3 sqrt(V_tot), at most 15 fits.
    Not reached: deviation D1 (the midpoint of a two-point cycle) when its two conditions hold; otherwise the
    run stops.  A centre that is reached is returned exactly as fit3 returns it."""
    path = []

    def fn(t):
        path.append(np.array(t, dtype=np.float64))
        return stat2_fn(t)

    with np.errstate(divide="ignore", invalid="ignore"):
        s_obs = stat2_fn(G.theta_array(theta_star)) if form_stats is None else form_stats
        c = G3.fit3(s_obs, fn, cfg["J"], cfg["C"], cfg["prior"], cfg["err"], max_fits=15, tol=CENTRE_TOL,
                    recompute=recompute, exact_chi2=True)
    if c["converged"]:
        return c
    # path: the points at which S2 was evaluated; the last one is theta_hat (the evaluation of the exact chi2)
    err = np.asarray(c["err"], dtype=np.float64)
    last = [float("{:.2e}".format(x)) for x in c["moves"][-4:]]
    if len(path) < 4 or not np.array_equal(path[-1], c["theta_hat"]):
        raise RuntimeError("the expected centre did not reach 1e-3 sqrt(V_tot) in 15 fits (6.4): stop; last moves {}".format(last))
    two_apart = [float(np.max(np.abs(path[-1] - path[-3]) / err)), float(np.max(np.abs(path[-2] - path[-4]) / err))]
    half = np.abs(path[-1] - path[-2]) / (2.0 * err)
    if not (max(two_apart) < CENTRE_TOL and float(np.max(half)) <= HALF_DISTANCE_LIMIT):
        raise RuntimeError("the expected centre did not reach 1e-3 sqrt(V_tot) in 15 fits (6.4) and deviation D1 does not apply "
                           "(points two fits apart differ by {:.2e} and {:.2e} errors, largest half distance {:.2e}): stop; "
                           "last moves {}".format(two_apart[0], two_apart[1], float(np.max(half)), last))
    mid = 0.5 * (path[-1] + path[-2])
    ok = np.isfinite(s_obs)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (s_obs - stat2_fn(mid))[ok]
    if not np.isfinite(r).all():
        raise RuntimeError("the model has a statistic that is not finite in a used bin at the midpoint: stop")
    chi2 = float(r @ sla.cho_solve(sla.cho_factor(np.asarray(c["C"])[np.ix_(ok, ok)]), r))
    note = {"label": label, "half_distance_in_errors": half, "largest_half_distance": float(np.max(half)),
            "limit": HALF_DISTANCE_LIMIT, "points_two_fits_apart_differ_by": two_apart, "point_a": path[-2], "point_b": path[-1],
            "chi2_exact_at_a": None, "chi2_exact_at_b": float(c["chi2_exact"]), "chi2_exact_at_the_midpoint": chi2,
            "moves": [float(x) for x in c["moves"]], "recomputed": bool(c["recomputed"])}
    MIDPOINTS.append(note)
    c.update({"theta_hat": mid, "chi2": chi2, "chi2_exact": chi2, "midpoint": note})
    return c


def ref2_stat_fn(models, used, form=None):
    return lambda t: GG.stat_vec(models, t, used, form)


# ----------------------------------------------------------------------------- pseudo-experiments
def run_pes(cfg, P, theta, seed0, lo, hi, form=None, recompute=None):
    """Kernel-world pseudo-experiments lo .. hi - 1 of one run: what 6.1 item 7 asks to store, and the errors
    in force for each (those of the configuration, or the recomputed ones)."""
    rows = []
    for b in range(lo, hi):
        r = GG.one_pe(cfg, P, theta, [seed0, b], form, recompute=recompute)
        rows.append({"b": b, "theta_hat": r["theta_hat"], "chi2": r["chi2"], "n_fits": r["n_fits"], "converged": r["converged"],
                     "recomputed": r["recomputed"], "n_dropped": r["n_dropped"], "err": r["err"], "last_move": r["moves"][-1]})
    return {k: np.array([x[k] for x in rows]) for k in rows[0]}


def pulls_of(pe, m):
    return (pe["theta_hat"] - np.asarray(m)[None, :]) / pe["err"]


def count_lines(p, n_line, sign=None):
    """The lines of 6.6 on the pulls p of one parameter (n_line: 200 or 50)."""
    L = LINES[n_line]
    out = {"n": int(p.size), "mean": float(p.mean()), "in1": int(np.sum(np.abs(p) <= 1.0)), "in196": int(np.sum(np.abs(p) <= 1.96))}
    ok = abs(out["mean"]) <= L["mean"] and L["in1"][0] <= out["in1"] <= L["in1"][1] and out["in196"] >= L["in196"]
    if sign is not None:
        out["signed_mean"] = float((sign * p).mean())
        ok = ok and abs(out["signed_mean"]) <= L["mean"]
    out["pass"] = bool(ok and p.size == n_line)
    return out


def zero_test(pulls, V_tot):
    """0(e): N pbar^T R^-1 pbar with R the correlation matrix of V_tot."""
    d = np.sqrt(np.diag(V_tot))
    R = V_tot / np.outer(d, d)
    pbar = pulls.mean(axis=0)
    val = float(pulls.shape[0] * pbar @ np.linalg.solve(R, pbar))
    return {"value": val, "limit": LIM_0E, "mean_pull": pbar, "n": int(pulls.shape[0]), "pass": bool(val <= LIM_0E)}


def p_values(chi2, reference):
    ref = np.sort(np.asarray(reference))
    n_ge = ref.size - np.searchsorted(ref, np.asarray(chi2), side="left")
    return (1.0 + n_ge) / (ref.size + 1.0)


# ----------------------------------------------------------------------------- out-of-family forms
def median_excess(ch, hw):
    """Median of (|residual - centre| - 3 half-widths) of the muons beyond three half-widths, per |eta| group."""
    f = G.fsh()
    g = f.group4(ch["eta"])
    g2, d, ok = np.minimum(g // 2, 1), ch["r"] - ch["center"], (ch["r"] > -1.5) & (g < 4)
    out = []
    for k in (0, 1):
        ex = np.abs(d[ok & (g2 == k)]) - 3.0 * hw[k]
        out.append(float(np.median(ex[ex > 0.0])))
    return np.array(out)


def solve_amplitude(refit, kind, hw, lam, start):
    """(a), (b): the amplitude whose noise-free refit has a chi2 increment of lambda, to 1 per cent."""
    amp, hist, c = start, [], None
    for _ in range(12):
        c = refit(GG.make_form(kind, amp, hw))
        hist.append([amp, c["chi2_exact"]])
        if abs(c["chi2_exact"] / lam - 1.0) <= 0.01:
            return amp, c, hist
        slope = 2.0
        if len(hist) > 1 and hist[-1][0] != hist[-2][0] and hist[-1][1] > 0 and hist[-2][1] > 0:
            slope = float(np.clip(math.log(hist[-1][1] / hist[-2][1]) / math.log(hist[-1][0] / hist[-2][0]), 0.25, 3.0))
        amp = amp * (lam / c["chi2_exact"]) ** (1.0 / slope)
    raise RuntimeError("the amplitude of form ({}) was not solved to 1 per cent of lambda: stop".format(kind))


def two_error_amplitude(refit, kind, hw, grid, err):
    """The smallest amplitude at which the most shifted parameter is shifted by two errors (6.6, question
    four): amplitudes of the grid in turn; after the first that reaches 2, bisection with the previous one by
    the geometric mean (the midpoint with zero when the first value reaches it), until 2 +- 0.05 or 5 bisections."""
    def shift(amp):
        c = refit(GG.make_form(kind, amp, hw))
        return float(np.max(np.abs(c["theta_hat"]) / err)), float(c["chi2_exact"])

    hist, lo = [], None
    for amp in grid:
        s, x = shift(amp)
        hist.append([amp, s, x])
        if s >= 2.0:
            hi = amp
            for _ in range(5):
                if abs(s - 2.0) <= 0.05:
                    break
                mid = math.sqrt(lo * hi) if lo is not None else 0.5 * hi
                s, x = shift(mid)
                hist.append([mid, s, x])
                if s >= 2.0:
                    hi = mid
                else:
                    lo = mid
            return {"reached": True, "amplitude": hist[-1][0], "shift": hist[-1][1], "chi2_increment": hist[-1][2], "history": hist}
        lo = amp
    return {"reached": False, "amplitude": None, "shift": hist[-1][1], "chi2_increment": hist[-1][2], "history": hist}
