# -*- coding: utf-8 -*-
"""Driver of the second implementation of G3-r.

Written from the frozen text (PREREG_v1 sections 2 to 6, and deviation D1); the frozen libraries are imported,
never edited.  Every place where the text leaves a choice is marked ASSUMPTION and collected in the report.

Frozen primitives used as they are: g3fit3.stats3 / stats_core (statistics and the covariance of one entry),
g3fit3.jac_from / ref_read (derivatives from the +-step sums), g3fit3.covariance3 (C), g3fit3.algebra (6.4),
g3fit3.t_matrix (the noise part T of F), g3fit3.fit3 (the fit of 6.3), g3fit3_gpu.* (draws, model, sums).
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
KIT = r"D:\otus_program_data\gdrv2_kit"
if LIB not in sys.path:
    sys.path.insert(0, LIB)

import numpy as np
import g3fit3 as G3
import g3fit as G
import g3fit2 as G2
import g3fit3_gpu as GPU

NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
# section 4 of the frozen text (fsh2's table has d_g1 = 8e-3; the frozen text says 2e-2 for the endcap d)
PRIOR = np.array([2e-3, 0.15, 2e-3, 2e-3, 2e-3, 3e-3, 2e-3, 0.15, 8e-3, 8e-3, 2e-2, 3e-3])
N_D = {"K": {"Z": 385185, "J": 145089}, "S": {"Z": 38518, "J": 14509}, "Z": {"Z": 385185},
       "F": {"Z": 38518}, "D": {"Z": None, "J": None}}
WHICH = {"K": ("Z", "J"), "S": ("Z", "J"), "Z": ("Z",), "F": ("Z",), "D": ("Z", "J")}
STATE = {}


# ----------------------------------------------------------------------------- loading
def setup(threads=8):
    STATE["f"] = GPU.setup(threads=threads)
    return STATE["f"]


def load_pool(name):
    with np.load(os.path.join(OUT, "pool_%s.npz" % name)) as z:
        p = {k: z[k] for k in z.files}
    p["n"] = int(p["n"])
    return p


def pools():
    if "pools" not in STATE:
        pz, pj = load_pool("z"), load_pool("j")
        STATE["pools"] = {"Z": pz, "J": pj}
        STATE["pools_dev"] = {"Z": GPU.pool_to_device(pz), "J": GPU.pool_to_device(pj)}
    return STATE["pools"], STATE["pools_dev"]


def kit(name):
    with np.load(os.path.join(KIT, name + ".npz")) as z:
        return {k: z[k] for k in z.files}


def references():
    if "refs" not in STATE:
        STATE["refs"] = {k: kit(k) for k in ("ref1", "ref2", "out1", "out2")}
    return STATE["refs"]


def vm_models():
    """The 200 independent models of 6.4 (the kit's seed table), as sums per bin."""
    if "vm" not in STATE:
        a, b = kit("vm_000_100"), kit("vm_100_200")
        if not np.array_equal(np.concatenate([a["index"], b["index"]]), np.arange(200)):
            raise RuntimeError("the 200 models of the kit are not in one series")
        STATE["vm"] = {"Z": np.concatenate([a["Z"], b["Z"]]), "J": np.concatenate([a["J"], b["J"]])}
    return STATE["vm"]


def refmodels():
    """The two reference models as objects, rebuilt with the frozen primitive (needed wherever S(0) is not
    enough: the expected centres of 6.4, the recomputed J, J2 and C of 6.3 item 4, the fit at theta != 0).

    ASSUMPTION A1: the kit stores the reference models only at theta = 0 and at +- one step, so a model that
    can be evaluated at any theta has to be built.  This uses g3fit3_gpu.reference_model with the frozen
    seeds (g3fit3.SEEDS["ref1"], ["ref2"]).  The kit's own sums cannot be re-derived from the pool (the two
    are statistically independent draws of the same pool; measured difference in the report)."""
    if "refmodels" not in STATE:
        pools_h, pools_d = pools()
        out = {}
        for res in ("Z", "J"):
            out[res] = {k: GPU.reference_model(res, pools_d[res], [G3.SEEDS["ref" + k]]) for k in ("1", "2")}
        STATE["refmodels"] = out
    return STATE["refmodels"]


# ----------------------------------------------------------------------------- statistics and derivatives
def stats_at(res, theta, which="1"):
    """Statistics (bins, 3) of a reference model at theta."""
    sums = GPU.model_sums(refmodels()[res][which], G.theta_array(theta))
    return G3.stats3(res, sums)[0]


def sums_at(res, theta, which="1"):
    sums = GPU.model_sums(refmodels()[res][which], G.theta_array(theta))
    return sums


def jac_at(res, theta, which="1"):
    """Central differences around theta with fsh2's steps (6.1 item 4): (bins, 3, 12)."""
    t0, out = G.theta_array(theta), []
    for p in range(12):
        side = []
        for sign in (1.0, -1.0):
            t = t0.copy()
            t[p] += sign * G3.step_of(res, p)
            side.append(sums_at(res, t, which))
        out.append(side)
    pm = np.array(out)                                        # (12, 2, bins, N_S)
    return G3.jac_from(res, pm)


def cov_at(res, theta, which="1"):
    """Covariance of one entry at theta, and the sums of the model (bins, N_S)."""
    s = sums_at(res, theta, which)
    return G3.stats3(res, s)[1], s


# ----------------------------------------------------------------------------- one configuration
def expect_of(ref, res, n_d):
    s0 = ref["sums0_" + res].sum(axis=(0, 1))
    return float(n_d) * s0[:, 0] / (float(ref["w_total_" + res]) * float(ref["n_rep_" + res]))


def expect_data(ref, res):
    f = G.fsh()
    s0 = ref["sums0_" + res].sum(axis=(0, 1))
    nr = float(ref["n_rep_" + res])
    wb = s0[:, 0] / nr
    n_cell = wb.size // (f.N_PHI * f.N_CLS[res])
    wc = wb.reshape(n_cell, f.N_PHI * f.N_CLS[res]).sum(axis=1)
    counts = np.asarray(f.data_counts()[G.DATA_KEY[res]], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.repeat(counts / wc, f.N_PHI * f.N_CLS[res]) * wb


def table_from(ref1, ref2, res, expect):
    """6.1 item 2: at least N_MIN expected pairs in the fitted sample, finite covariance, finite derivatives
    in both reference models."""
    with np.errstate(invalid="ignore"):
        return ((expect >= G.fsh().N_MIN) & np.isfinite(G3.stats3(res, ref1["sums0_" + res].sum(axis=(0, 1)))[1]).all(axis=(1, 2))
                & np.isfinite(G3.jac_from(res, ref1["sums_pm_" + res].sum(axis=(2, 3)))).all(axis=(1, 2))
                & np.isfinite(G3.jac_from(res, ref2["sums_pm_" + res].sum(axis=(2, 3)))).all(axis=(1, 2))
                & np.isfinite(G3.stats3(res, ref2["sums0_" + res].sum(axis=(0, 1)))[0]).all(axis=1))


def build(name, ref_pair=("ref1", "ref2")):
    """One configuration of 6.1 and 6.3."""
    refs = references()
    r1, r2 = refs[ref_pair[0]], refs[ref_pair[1]]
    which = WHICH[name]
    expect, sizes = {}, {}
    for res in which:
        if name == "D":
            expect[res], sizes[res] = expect_data(r1, res), None
        else:
            sizes[res] = N_D[name][res]
            expect[res] = expect_of(r1, res, sizes[res])
    used = {res: table_from(r1, r2, res, expect[res]) for res in which}
    jac, jac2, covs = {}, {}, {}
    for res in which:
        jac[res] = G3.jac_from(res, r1["sums_pm_" + res].sum(axis=(2, 3)))
        jac2[res] = G3.jac_from(res, r2["sums_pm_" + res].sum(axis=(2, 3)))
        covs[res] = G3.stats3(res, r1["sums0_" + res].sum(axis=(0, 1)))[1]
    J = G.flat(jac, used, 2)
    J2 = G.flat(jac2, used, 2)
    C = G3.covariance3(used, {res: {"cov": covs[res], "expect": expect[res]} for res in which})
    vm = vm_models()
    with np.errstate(divide="ignore", invalid="ignore"):
        S_r = G.flat({res: G3.stats3(res, vm[res])[0] for res in which}, used)
    alg = G3.algebra(J, J2, C, PRIOR, S_r)
    dev = G.flat({res: G3.jac_dev(r1, res, "pairs") for res in which}, used, 2)
    T = G3.t_matrix(dev, np.linalg.inv(C))
    cfg = {"name": name, "which": list(which), "n_d": sizes, "expect": expect, "used": used, "J": J, "J2": J2,
           "C": C, "prior": PRIOR.copy(), "alg": alg, "T": T,
           "n_stat": {res: int(np.count_nonzero(used[res])) for res in which},
           "err": np.sqrt(np.diag(alg["V_tot"])), "delivered": alg["delivered"],
           "ratio": np.sqrt(np.diag(alg["V_tot"]) / np.diag(alg["V_stat"]))}
    return cfg


def build_F():
    """The full-simulation configuration of 6.1 and 6.2, as the frozen text names it: the *cell table of the
    small sample* ("ä¸Žå‰ä¸€å¼ çš„ Z éƒ¨åˆ†ç›¸åŒ"), and J, J2, C from the reference model of the pairs outside
    world F and its second one, i.e. the kit's out1 and out2 (6.2: "Jã€Cã€Aã€m æ¥è‡ªä¸€ä»½åªç”¨æ± é‡Œä¸å±žäºŽä¸–ç•Œ F
    çš„é‚£äº›å¯¹åšçš„å‚è€ƒæ¨¡åž‹ï¼ˆåŠå®ƒçš„ç¬¬äºŒä»½ï¼‰").  cmf: nothing is fitted here; the task asks for the numbers only."""
    refs = references()
    r1, r2 = refs["out1"], refs["out2"]
    which = WHICH["F"]
    n_d = N_D["F"]["Z"]
    used = {"Z": dict(build("S")["used"])["Z"]}
    per = {res: G3.ref_read(r1, res, n_d) for res in which}
    expect = {res: per[res]["expect"] for res in which}
    J = G.flat({res: per[res]["jac"] for res in which}, used, 2)
    J2 = G.flat({res: G3.jac_from(res, r2["sums_pm_" + res].sum(axis=(2, 3))) for res in which}, used, 2)
    covs = {res: G3.stats3(res, r1["sums0_" + res].sum(axis=(0, 1)))[1] for res in which}
    C = G3.covariance3(used, {res: {"cov": covs[res], "expect": expect[res]} for res in which})
    vm = kit("vmf_000_100")                     # 6.4: the full-simulation world has its own 100 models
    S_r = G.flat({res: G3.stats3(res, vm[res])[0] for res in which}, used)
    alg = G3.algebra(J, J2, C, PRIOR, S_r)
    dev = G.flat({res: G3.jac_dev(r1, res, "pairs") for res in which}, used, 2)
    T = G3.t_matrix(dev, np.linalg.inv(C))
    cfg = {"name": "F", "which": list(which), "n_d": {"Z": n_d}, "expect": expect, "used": used, "J": J,
           "J2": J2, "C": C, "prior": PRIOR.copy(), "alg": alg, "T": T,
           "n_stat": {res: int(np.count_nonzero(used[res])) for res in which},
           "err": np.sqrt(np.diag(alg["V_tot"])), "delivered": alg["delivered"],
           "ratio": np.sqrt(np.diag(alg["V_tot"]) / np.diag(alg["V_stat"]))}
    return cfg


def save_config(cfg):
    alg = cfg["alg"]
    np.savez(os.path.join(OUT, "cfg_%s.npz" % cfg["name"]),
             J=cfg["J"], C=cfg["C"], V_tot=alg["V_tot"], V_stat=alg["V_stat"],
             V_m=alg.get("V_m", np.zeros((12, 12))), prior=cfg["prior"], err=cfg["err"],
             used_Z=np.asarray(cfg["used"].get("Z", np.zeros(288, bool))),
             used_J=np.asarray(cfg["used"].get("J", np.zeros(144, bool))),
             n_d=np.array([-1.0 if cfg["n_d"].get(r) is None else float(cfg["n_d"][r]) for r in ("Z", "J")]),
             which=np.array(cfg["which"]))


# ----------------------------------------------------------------------------- algebra at another point
def algebra_at(cfg, theta, need_T=False):
    """J, J2, C, A, V_tot, err at theta from the rebuilt reference models (6.3 item 4: C from the first
    reference model at theta with the cell table unchanged)."""
    which, used = cfg["which"], cfg["used"]
    J, J2, covs, expect = {}, {}, {}, {}
    for res in which:
        J[res] = jac_at(res, theta, "1")
        J2[res] = jac_at(res, theta, "2")
        covs[res], s = cov_at(res, theta, "1")
        ref = references()["ref1"]
        nr = float(ref["n_rep_" + res])
        if cfg["n_d"][res] is None:
            raise RuntimeError("no sample size for the data configuration")
        expect[res] = float(cfg["n_d"][res]) * s[:, 0] / (float(ref["w_total_" + res]) * nr)
        if not np.isfinite(covs[res][used[res]]).all() or not np.isfinite(expect[res][used[res]]).all():
            raise RuntimeError("{}: a bin of the table is empty or its covariance at theta is not finite "
                               "(6.1 item 6): stop".format(res))
        if not (np.isfinite(J[res][used[res]]).all() and np.isfinite(J2[res][used[res]]).all()):
            raise RuntimeError("{}: a derivative at theta is not finite (6.1 item 6): stop".format(res))
    Jf = G.flat(J, used, 2)
    J2f = G.flat(J2, used, 2)
    C = G3.covariance3(used, {res: {"cov": covs[res], "expect": expect[res]} for res in which})
    vm = vm_models()
    S_r = G.flat({res: G3.stats3(res, vm[res])[0] for res in which}, used)
    alg = G3.algebra(Jf, J2f, C, cfg["prior"], S_r)
    return {"J": Jf, "J2": J2f, "C": C, "alg": alg, "err": np.sqrt(np.diag(alg["V_tot"]))}


# ----------------------------------------------------------------------------- the fit of 6.3
def stat_fn_of(cfg, models=None, which="2"):
    """S(theta) of a configuration: the second reference model, or one model per resonance."""
    used = cfg["used"]
    if models is not None:
        return lambda th: GPU.stat_vec(models, th, used)
    return lambda th: G.flat({res: stats_at(res, th, which) for res in used}, used)


def recompute_cb(cfg, with_J2=True):
    """The callback of 6.3 item 4: J, J2 and C at the point given, kept from then on."""
    def cb(theta):
        got = algebra_at(cfg, theta)
        return got["J"], got["C"], got["err"]
    return cb


def fit_pe(cfg, S_obs, models, recompute=None):
    """The fit of 6.3 on one pseudo-experiment."""
    return G3.fit3(S_obs, stat_fn_of(cfg, models), cfg["J"], cfg["C"], cfg["prior"], cfg["err"],
                   recompute=recompute)


# ----------------------------------------------------------------------------- the expected centre (6.4 + D1)
def centre_iteration(S_obs, stat2, J, C, prior, err, recompute=None, max_fits=15, tol=1.0e-3):
    """6.3's iteration with S2 as the model and the stopping line of 6.4 (moves below 1e-3 sqrt(V_tot),
    at most 15 fits).  Same formulas as g3fit3.fit3; the trajectory is kept for deviation D1.
    Returns the last point, the exact chi2 there, the number of fits, convergence, the moves and the points."""
    prior = np.asarray(prior, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    Pinv = np.diag(1.0 / prior ** 2)
    ok = np.isfinite(S_obs)

    def lin(Jm, Cm):
        cho = G3.sla.cho_factor(Cm[np.ix_(ok, ok)])
        CiJ = G3.sla.cho_solve(cho, Jm[ok])
        return cho, CiJ, np.linalg.inv(Jm[ok].T @ CiJ + Pinv)

    cho, CiJ, K = lin(J, C)
    theta, n_fits, moves, points, recomputed = np.zeros(len(prior)), 0, [], [], False
    while True:
        S = stat2(theta)
        d = (S_obs - S)[ok]
        if not np.isfinite(d).all():
            raise RuntimeError("the model has a statistic that is not finite in a used bin")
        step = K @ (CiJ.T @ d - Pinv @ theta)
        theta = theta + step
        n_fits += 1
        moves.append(float(np.max(np.abs(step) / err)))
        points.append(theta.copy())
        if n_fits == 1 and not recomputed and recompute is not None and np.any(np.abs(theta) > 2.0 * prior):
            J, C, err = recompute(theta)
            cho, CiJ, K = lin(J, C)
            recomputed, n_fits, moves, points = True, 0, [], []
            continue
        if moves[-1] < tol or n_fits >= max_fits:
            break
    out = {"theta": theta, "n_fits": n_fits, "converged": bool(moves[-1] < tol), "moves": moves,
           "points": points, "recomputed": recomputed, "err": err, "J": J, "C": C, "ok": ok}
    d = (S_obs - stat2(theta))[ok]
    out["chi2"] = float(d @ G3.sla.cho_solve(cho, d))
    return out


def d1_decision(points, err):
    """The two conditions of deviation D1 on the last four points of a two-point cycle (12th, 13th, 14th,
    15th): (1) the 15th against the 13th and the 14th against the 12th differ by less than 1e-3 sqrt(V_tot);
    (2) half the distance of the 14th and the 15th is at most 0.1 / sqrt(200) = 0.00707 sqrt(V_tot).
    Returns (ok, midpoint, half_distance, info)."""
    err = np.asarray(err, dtype=np.float64)
    if len(points) < 4:
        return False, None, float("inf"), {"reason": "fewer than four points"}
    p12, p13, p14, p15 = points[-4], points[-3], points[-2], points[-1]
    d_odd = float(np.max(np.abs(p15 - p13) / err))
    d_even = float(np.max(np.abs(p14 - p12) / err))
    half = 0.5 * np.abs(p15 - p14) / err
    cond1 = bool(d_odd < 1.0e-3 and d_even < 1.0e-3)
    cond2 = bool(np.max(half) <= 0.1 / np.sqrt(200.0))
    return bool(cond1 and cond2), 0.5 * (p14 + p15), float(np.max(half)), {
        "d_15_13": d_odd, "d_14_12": d_even, "half_max": float(np.max(half)),
        "cond_cycle": cond1, "cond_close": cond2, "line_1e-3": 1.0e-3,
        "line_half": 0.1 / np.sqrt(200.0)}


def centre(cfg, theta_star, recompute=True):
    """The expected centre m of 6.4, with deviation D1."""
    theta_star = G.theta_array(theta_star)
    S_obs = G.flat({res: stats_at(res, theta_star, "2") for res in cfg["which"]}, cfg["used"])
    cb = recompute_cb(cfg) if recompute else None
    stat2 = stat_fn_of(cfg, which="2")
    it = centre_iteration(S_obs, stat2, cfg["J"], cfg["C"], cfg["prior"], cfg["err"], recompute=cb)
    it["S_obs"] = S_obs
    it["is_midpoint"] = False
    it["half_distance"] = 0.0
    it["d1"] = None
    if it["converged"]:
        return it
    ok, mid, half, info = d1_decision(it["points"], it["err"])
    it["d1"] = info
    it["half_distance"] = half
    if not ok:
        raise RuntimeError("the centre did not reach 1e-3 sqrt(V_tot) in 15 fits and D1 does not apply "
                           "({}): stop".format(info))
    it["theta"] = mid
    it["is_midpoint"] = True
    okm = it["ok"]
    dd = (S_obs - stat2(mid))[okm]
    it["chi2"] = float(dd @ G3.sla.cho_solve(G3.sla.cho_factor(it["C"][np.ix_(okm, okm)]), dd))
    return it



