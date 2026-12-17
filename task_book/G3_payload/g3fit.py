# -*- coding: utf-8 -*-
"""g3fit -- linear fit of the twelve parameters of the correction layer to the statistics of the Fisher forecast.

A library: importing it reads nothing and changes nothing.  Call setup(seed) first.  It loads the frozen forecast
driver studies\\FSH2\\fsh2.py (sha256 checked) and re-uses its functions for the kernel draws, the sums per bin,
the statistics, the derivatives and the forecast algebra.  Nothing of fsh2 is copied except the loop of central
differences around a point other than zero (jac24), which fsh2 has only at zero.

Parameters.  Twelve numbers in the order of fsh2.par_names(2):
    a_g0 kappa_g0 c_g0 s_g0 d_g0 eps_g0  a_g1 kappa_g1 c_g1 s_g1 d_g1 eps_g1
(g0: |eta| < 1.2, g1: 1.2 to 2.4).  A theta is an array of twelve, or a dict such as {"a_g0": 1e-3}.
Statistics.  Per bin (mean mass, sd of the mass, mean Q) inside the fixed window.  Z: 6 cells x 12 phi bins x
4 classes ("split" binning of fsh2), J/psi: 12 cells x 12 phi bins.  A vector of statistics lists the used bins
of the Z first, then of the J/psi, three numbers per bin.  `used` is {"Z": mask over 288 bins, "J": mask over 144}.
Which bins are used.  fsh2's rule: at least fsh2.N_MIN = 100 expected pairs in the sample that is fitted, and a
finite covariance.  `size` says which sample: "data" (the recorded numbers of data pairs per cell, as fsh2),
"model" (one draw of the simulated sample: for the Z the 385,185 pairs of world F, the size of a pseudo-experiment),
a number (that many times "model"), or {"Z": pairs per bin, "J": pairs per bin}.
"""
import math
import os
import sys

import numpy as np
from scipy import linalg as sla
from scipy import stats as sps

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_KIT = os.path.join(ROOT, "src", "otus_analysis", "taskkit")
P_FSH2 = os.path.join(ROOT, "studies", "FSH2", "fsh2.py")
SHA_FSH2 = "2c60972645f79bf059285a9071b5df31295413b642dc69880684821976a915af"
SEED_OFFSET = {"Z": 0, "J": 10000}      # as fsh2.run_resonance: kernel draws of the model use SEED + offset + k
DATA_KEY = {"Z": "Z", "J": "J_N2"}
CACHE = {}                               # the only state: frozen module, worlds, draws, baselines, derivatives


# ----------------------------------------------------------------------------- loading
def setup(seed, n_rep=None):
    """Load fsh2.py as a frozen module with `seed` as its seed (through the variable FSH2_TRIAL_SEED that fsh2
    reads for trial runs, restored afterwards).  All model-side random numbers follow from it as in fsh2:
    kernel draws seed + k (Z) and seed + 10000 + k (J/psi), groups of pairs seed + 900, symmetry copies
    seed + 950 + k.  n_rep: {"Z": draws per pair, "J": ...}; default fsh2's 16 and 300."""
    if "fsh2" in CACHE:
        if CACHE["seed"] != int(seed):
            raise RuntimeError("setup was already called with seed {}".format(CACHE["seed"]))
        return CACHE["fsh2"]
    if P_KIT not in sys.path:
        sys.path.insert(0, P_KIT)
    import taskkit as T
    old = os.environ.get("FSH2_TRIAL_SEED")
    os.environ["FSH2_TRIAL_SEED"] = str(int(seed))
    try:
        mod = T.load_frozen("fsh2_frozen", P_FSH2, SHA_FSH2)
    finally:
        if old is None:
            del os.environ["FSH2_TRIAL_SEED"]
        else:
            os.environ["FSH2_TRIAL_SEED"] = old
    if mod.SEED != int(seed):
        raise RuntimeError("fsh2 did not take the seed")
    CACHE.update({"fsh2": mod, "seed": int(seed), "T": T, "n_rep": dict(n_rep or {})})
    return mod


def fsh():
    """The frozen fsh2 module."""
    if "fsh2" not in CACHE:
        raise RuntimeError("call setup(seed) first")
    return CACHE["fsh2"]


def check_inputs():
    """sha256 of the thirteen inputs of fsh2 (kernel, layer, samples, data counts): True if all match."""
    return bool(CACHE["T"].check_inputs(fsh().P_INPUTS)["pass"])


def names():
    """The twelve parameter names in order."""
    return fsh().par_names(2)


def columns(which):
    """Indices of parameters: which is a list of names such as "a_g0", or of kinds such as "a" (both groups)."""
    return [i for i, n in enumerate(names()) if n in which or n.split("_")[0] in which]


def theta_array(theta):
    """Twelve floats from an array of twelve, a dict {name: value} (missing: 0), or None (zero)."""
    if theta is None:
        return np.zeros(12)
    if isinstance(theta, dict):
        unknown = set(theta) - set(names())
        if unknown:
            raise KeyError("unknown parameters {}".format(sorted(unknown)))
        return np.array([float(theta.get(n, 0.0)) for n in names()])
    out = np.asarray(theta, dtype=np.float64)
    if out.shape != (12,):
        raise ValueError("theta must have twelve entries")
    return out


def par4(theta):
    """theta in the form fsh2 uses: {name: four values}, the four |eta| groups of fsh2 merged two by two."""
    t = theta_array(theta)
    return {name: np.repeat(t[k::6], 2) for k, name in enumerate(fsh().NAMES)}


def prior_sigma(overrides=None):
    """fsh2's priors (one sigma) in the order of names(); overrides: {name: sigma}, e.g. {"d_g1": 2e-2}."""
    sig = fsh().prior_sigma(2)
    for k, v in (overrides or {}).items():
        sig[names().index(k)] = float(v)
    return sig


# ----------------------------------------------------------------------------- model side
def model(res):
    """World and kernel draws of one resonance, exactly as fsh2.run_resonance makes them (cached)."""
    if CACHE.get(("record", res)):
        raise RuntimeError("{}: a stored record is loaded, the draws are not available".format(res))
    if ("model", res) not in CACHE:
        f = fsh()
        w = f.world(res)
        n_rep = int(CACHE["n_rep"].get(res, f.RES[res]["n_rep"]))
        CACHE[("model", res)] = {"w": w, "pre": f.prepare(res, w, n_rep, f.SEED + SEED_OFFSET[res]), "n_rep": n_rep}
    return CACHE[("model", res)]


def stats_loo(res, sm):
    """From sums (groups, bins, 9): statistics (bins, 3), covariance for one pair (bins, 3, 3), and the
    statistics with each group of pairs left out (groups, bins, 3)."""
    f = fsh()
    tot, m_nom = sm.sum(axis=0), f.RES[res]["m"]
    st, cov = f.stats_of(tot, m_nom)
    return st, cov, np.stack([f.stats_of(tot - part, m_nom)[0] for part in sm])


def baseline(res):
    """Model at theta = 0: statistics, covariance for one pair, pairs per bin and per cell in one draw."""
    if ("base", res) not in CACHE:
        f, m = fsh(), model(res)
        sm, tot, bad = f.sums(res, m["w"], m["pre"], f.par_zero())
        st, cov, loo = stats_loo(res, sm)
        CACHE[("base", res)] = {"stats": st, "cov_pair": cov, "loo": loo, "n_invalid": int(bad),
                                "weight_bin": sm.sum(axis=0)[:, 0] / m["n_rep"], "weight_cell": tot / m["n_rep"]}
    return CACHE[("base", res)]


def load_record(res, path, sha256):
    """Fill the cache of one resonance from a block written by fsh2 (S2_Z.json, S2_J.json) instead of making
    draws: baseline and derivatives at theta = 0.  For reproducing the forecast from its own record."""
    f, T = fsh(), CACHE["T"]
    if T.sha256_file(path) != sha256:
        raise RuntimeError("sha256 mismatch: " + path)
    blk = T.load_json(path)
    sub = {k: f.arr(v) for k, v in blk["bins"]["split"].items()}
    CACHE[("record", res)] = {"seed": blk["seed"], "n_rep": blk["n_rep"], "n_pairs": blk["n_pairs"]}
    CACHE[("base", res)] = {"stats": sub["stats"], "cov_pair": sub["cov_pair"], "loo": None,
                            "weight_bin": sub["weight_bin"], "weight_cell": f.arr(blk["weight_cell_range"])}
    mm = f.merge_matrix(2)
    CACHE[("jac", res, (0.0,) * 12)] = (sub["jac"] @ mm, sub["jac_dev"] @ mm)


def pairs_per_bin(res, size="data"):
    """Expected pairs per bin of the sample that is fitted (see the module docstring for `size`).
    "data": (data pairs of the cell) x (model pairs of the bin) / (model pairs of the cell), as fsh2.fisher."""
    b = baseline(res)
    wb, wc = b["weight_bin"], b["weight_cell"]
    if isinstance(size, dict):
        return np.asarray(size[res], dtype=np.float64)
    if size == "data":
        n_cell = np.asarray(fsh().data_counts()[DATA_KEY[res]], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.repeat(n_cell / wc, wb.size // wc.size) * wb
    return (1.0 if size == "model" else float(size)) * wb


def bins_used(which="ZJ", size="data"):
    """{"Z": mask, "J": mask}: bins with at least fsh2.N_MIN expected pairs in the fitted sample and a finite
    covariance.  (fsh2 also asks for finite derivatives; jacobian() raises if a used bin has none.)"""
    out = {}
    for res in which:
        with np.errstate(invalid="ignore"):
            out[res] = (pairs_per_bin(res, size) >= fsh().N_MIN) & np.isfinite(baseline(res)["cov_pair"]).all(axis=(1, 2))
    return out


def flat(per_res, used, tail=1):
    """Join the arrays of the resonances in `used` on their used bins.  tail = 1: (..., bins, 3) becomes
    (..., statistics); tail = 2: (..., bins, 3, k) becomes (..., statistics, k)."""
    parts = []
    for res, msk in used.items():
        a = np.asarray(per_res[res])
        ax = a.ndim - 1 - tail                                       # the axis of the bins
        a = np.compress(msk, a, axis=ax)
        parts.append(a.reshape(a.shape[:ax] + (-1,) + a.shape[ax + 2:]))
    return np.concatenate(parts, axis=parts[0].ndim - tail)


def statistics(theta=None, which="ZJ", used=None, size="data"):
    """(S, used): all statistics of the model at theta, from the kernel draws with common random numbers (the
    same draws at every theta), and the masks of the bins.  Pass `used` back in every later call so that all
    vectors refer to the same bins; when it is None the masks of bins_used(which, size) are made."""
    f, t = fsh(), theta_array(theta)
    used = bins_used(which, size) if used is None else used
    per = {}
    for res in used:
        if not np.any(t):
            per[res] = baseline(res)["stats"]
        else:
            m = model(res)
            per[res] = f.stats_of(f.sums(res, m["w"], m["pre"], par4(t))[0].sum(axis=0), f.RES[res]["m"])[0]
    return flat(per, used), used


def jac24(res, t):
    """Central differences around t with fsh2's steps, one of fsh2's four groups at a time: derivatives
    (bins, 3, 24) and their changes with one group of pairs left out (groups, bins, 3, 24).  The same loop as
    fsh2.jacobian, which is used instead when t is zero."""
    f, m = fsh(), model(res)
    if not np.any(t):
        jac, dev, _ = f.jacobian(res, m["w"], m["pre"])
        return jac["split"], dev["split"]
    nb, m_nom, base = f.n_bins(res, "split"), f.RES[res]["m"], par4(t)
    jac, dev = np.zeros((nb, 3, 24)), np.zeros((f.N_JK, nb, 3, 24))
    for g in range(4):
        for k, name in enumerate(f.NAMES):
            h, col, side = f.STEP[name] * f.STEP_RES[res].get(name, 1.0), g * 6 + k, []
            for sign in (1.0, -1.0):
                p = {key: v.copy() for key, v in base.items()}
                p[name][g] += sign * h
                side.append(f.sums(res, m["w"], m["pre"], p)[0])
            tp, tn = side[0].sum(axis=0), side[1].sum(axis=0)
            jac[:, :, col] = (f.stats_of(tp, m_nom)[0] - f.stats_of(tn, m_nom)[0]) / (2.0 * h)
            for i in range(f.N_JK):
                dev[i, :, :, col] = ((f.stats_of(tp - side[0][i], m_nom)[0] - f.stats_of(tn - side[1][i], m_nom)[0])
                                     / (2.0 * h) - jac[:, :, col])
    return jac, dev


def jacobian(theta0=None, which="ZJ", used=None, size="data", with_dev=False):
    """J (statistics, 12): d S / d theta at theta0 by central differences with fsh2's steps and common random
    numbers.  At theta0 = 0 fsh2.jacobian is called; elsewhere the same differences are taken around theta0.
    The 24 columns of fsh2's four groups are added two by two (fsh2.merge_matrix).  with_dev: also return the
    changes of J with each of the fsh2.N_JK groups of pairs left out, (groups, statistics, 12)."""
    f, t = fsh(), theta_array(theta0)
    used = bins_used(which, size) if used is None else used
    jac, dev = {}, {}
    for res in used:
        key = ("jac", res, tuple(float(v) for v in t))
        if key not in CACHE:
            j24, d24 = jac24(res, t)
            CACHE[key] = (j24 @ f.merge_matrix(2), d24 @ f.merge_matrix(2))
        jac[res], dev[res] = CACHE[key]
        if not (np.isfinite(jac[res][used[res]]).all() and np.isfinite(dev[res][:, used[res]]).all()):
            raise RuntimeError("{}: a used bin has a derivative that is not finite".format(res))
    return (flat(jac, used, 2), flat(dev, used, 2)) if with_dev else flat(jac, used, 2)


def covariance(which="ZJ", size="data", used=None, terms="stat"):
    """C (statistics, statistics) for a sample of the given size.
    terms = "stat": for every bin the 3 x 3 covariance of (mean, sd, mean Q) of one pair, from the moments of
        the model at theta = 0 (delta method, fsh2.stats_of), divided by the expected pairs of the bin.  Bins
        hold different pairs, so C is block-diagonal.  This is all there is for the Z.
    terms = "forecast": for the J/psi also what fsh2's base scenario adds: the statistical part times
        (1 + 2 background / signal) of the cell, and relative floors (peak 3e-4, width 3 per cent) common to
        the bins of a cell.  Use it only with size = "data".
    Not included: the sampling noise of the model.  It is not block-diagonal and its leave-one-group-out
    estimate has rank 15, so it cannot be inverted inside C; see model_dev() and information()."""
    f = fsh()
    used = bins_used(which, size) if used is None else used
    blocks = []
    for res, msk in used.items():
        b, nb, idx = baseline(res), pairs_per_bin(res, size), np.flatnonzero(msk)
        cell = idx // (b["weight_bin"].size // b["weight_cell"].size)
        extra = terms == "forecast" and res == "J"
        infl = 1.0 + 2.0 * np.asarray(f.data_counts()["J_N2_bs"]) if extra else np.ones(cell.max() + 1)
        c = np.zeros((3 * idx.size, 3 * idx.size))
        for a, bi in enumerate(idx):
            c[3 * a:3 * a + 3, 3 * a:3 * a + 3] = infl[cell[a]] * b["cov_pair"][bi] / nb[bi]
        if extra:
            same, sd = cell[:, None] == cell[None, :], b["stats"][idx, 1]
            c[0::3, 0::3] += same * (f.BASE_FLOOR[0] * f.RES[res]["m"]) ** 2
            c[1::3, 1::3] += same * f.BASE_FLOOR[1] ** 2 * np.outer(sd, sd)
        blocks.append(c)
    return sla.block_diag(*blocks)


def model_dev(which="ZJ", used=None, size="data"):
    """Sampling noise of the model statistics S0 by fsh2's groups of pairs: rows D (groups, statistics) with
    D^T D an estimate (15 degrees of freedom, rank 15) of the covariance of S0.  It covers the finite number of
    generator pairs and of kernel draws.  Give it to fit(model_dev=...)."""
    f = fsh()
    used = bins_used(which, size) if used is None else used
    loo = flat({res: baseline(res)["loo"] for res in used}, used)
    return math.sqrt((f.N_JK - 1.0) / f.N_JK) * (loo - loo.mean(axis=0))


def information(J, C, dev=None):
    """(F, N): F = J^T C^-1 J, and the part of F that is expected to come from the sampling noise of J, as
    fsh2.fisher estimates it: (groups - 1) / groups times the sum over the groups of dev^T C^-1 dev."""
    cho = sla.cho_factor(C)
    F = J.T @ sla.cho_solve(cho, J)
    if dev is None:
        return F, np.zeros_like(F)
    n_jk = dev.shape[0]
    return F, (n_jk - 1.0) / n_jk * sum(d.T @ sla.cho_solve(cho, d) for d in dev)


def forecast(parts, sig, factor=None):
    """Posterior errors as fsh2 quotes them.  parts: one (F, N) per resonance; from each, factor x N is taken
    off (default fsh2.NOISE_FACTOR = 2) and negative eigenvalues in units of the prior are set to zero
    (fsh2.non_negative); the sum is read with fsh2.read_fisher.  Returns its dict (post_err, rho_par, ...)."""
    f = fsh()
    factor = f.NOISE_FACTOR if factor is None else factor
    total = sum(f.non_negative(F - factor * N, sig)[0] for F, N in parts)
    return f.read_fisher(total, sig)


# ----------------------------------------------------------------------------- the fit
def fit(S_obs, S0, J, C, prior_sigma, model_dev=None, noise_info=None):
    """One linear fit with a Gaussian prior centred at zero:
        theta_hat = (J^T C^-1 J + P^-1)^-1 J^T C^-1 (S_obs - S0),   post_cov = (J^T C^-1 J + P^-1)^-1.
    Statistics that are not finite in S_obs are left out (n_dropped).
    noise_info: the matrix N of information(); when given, J^T C^-1 J - N stands in both brackets.  J comes
        from a finite sample; its noise adds N to J^T C^-1 J on average and so pulls theta_hat towards zero by
        the share of N.  Taking N off once removes that on average (fsh2 takes it off twice to be safe in a
        forecast; here once, because the aim is an unbiased value).  Not for use with left-out statistics.
    chi2: the residuals S_obs - S0 - J theta_hat in the metric C^-1.  prior_term: theta_hat^T P^-1 theta_hat.
    p_value: of chi2 + prior_term with n_stat degrees of freedom.  That sum is the minimum of the whole
        objective; when the truth is distributed as the prior it is exactly chi-square with as many degrees of
        freedom as statistics, whatever the strength of the prior (the prior term pays for the parameters).
    p_value_fixed_truth: of chi2 alone with n_stat - k_eff degrees of freedom, k_eff = trace(post_cov F), the
        number of parameters the data fix.  Approximate; for a truth that is a fixed number (an injection).
    model_dev: rows from model_dev().  theta_hat is linear in S0, so the noise of S0 adds G D^T D G^T to the
        covariance of theta_hat (G = post_cov J^T C^-1): returned as cov_model, and total_err."""
    sig = np.asarray(prior_sigma, dtype=np.float64)
    d = np.asarray(S_obs, dtype=np.float64) - S0
    ok = np.isfinite(d)
    Jv, dv = J[ok], d[ok]
    cho = sla.cho_factor(C[np.ix_(ok, ok)])
    CiJ = sla.cho_solve(cho, Jv)
    F = Jv.T @ CiJ
    cov = np.linalg.inv(F - (0.0 if noise_info is None else noise_info) + np.diag(1.0 / sig ** 2))
    cov = 0.5 * (cov + cov.T)
    theta = cov @ (CiJ.T @ dv)
    r = dv - Jv @ theta
    chi2, prior_term = float(r @ sla.cho_solve(cho, r)), float(np.sum((theta / sig) ** 2))
    n, k_eff = int(ok.sum()), float(np.trace(cov @ F))
    out = {"theta_hat": theta, "post_cov": cov, "post_err": np.sqrt(np.diag(cov)), "chi2": chi2,
           "prior_term": prior_term, "n_stat": n, "n_dropped": int(ok.size - n), "k_eff": k_eff, "dof": n,
           "p_value": float(sps.chi2.sf(chi2 + prior_term, n)),
           "p_value_fixed_truth": float(sps.chi2.sf(chi2, n - k_eff)), "info": F}
    if model_dev is not None:
        dm = model_dev[:, ok] @ CiJ @ cov
        out["cov_model"] = dm.T @ dm
        out["total_err"] = np.sqrt(np.diag(cov + out["cov_model"]))
    return out


def fit_iterated(S_obs, C, prior_sigma, stat_fn, jac_fn, max_iter, theta_start=None, tol=0.1):
    """Fit, re-linearise at the result, fit again, until no parameter moves by more than tol posterior errors
    or max_iter fits are done.  stat_fn(theta) and jac_fn(theta) give S and J at theta.  A fit linearised at
    theta_k uses S0 = S(theta_k) - J_k theta_k, so the prior stays centred at zero (not at theta_k).
    Where it stops, J^T C^-1 (S_obs - S(theta)) = P^-1 theta holds with S evaluated, not linearised: the noise
    of J then costs precision but no longer pulls the value towards zero.  A jac_fn that always returns the
    derivatives of theta = 0 gives a cheap variant that re-evaluates only S (one evaluation per fit).
    Returns the last fit plus "converged", "n_fits" and "path" (one entry per fit)."""
    theta = np.zeros(len(prior_sigma)) if theta_start is None else np.asarray(theta_start, dtype=np.float64)
    path, res = [], None
    for it in range(int(max_iter)):
        S_k, J_k = stat_fn(theta), jac_fn(theta)
        res = fit(S_obs, S_k - J_k @ theta, J_k, C, prior_sigma)
        move = float(np.max(np.abs(res["theta_hat"] - theta) / res["post_err"]))
        path.append({"fit": it + 1, "linearised_at": theta.copy(), "theta_hat": res["theta_hat"].copy(),
                     "post_err": res["post_err"].copy(), "chi2": res["chi2"], "max_move_in_errors": move})
        theta = res["theta_hat"]
        if move < tol:
            break
    res = dict(res)
    res.update({"converged": bool(path[-1]["max_move_in_errors"] < tol), "n_fits": len(path), "path": path})
    return res


# ----------------------------------------------------------------------------- pseudo-data
def fullsim_draw(theta_star=None, bin_by="observed"):
    """The full-simulation reconstruction of the pairs of world F with theta_star injected, in the form of one
    'draw' of fsh2 (so that fsh2.sums can be used on it).  Injection as FND6c: the layer formula (fsh2.corrected,
    which adds eps) acts on the full-simulation residual r = pT_gen / pT_reco - 1, with the kernel's centre and
    the generator kinematics.  Bin of a pair as in fsh2.prepare, from reconstructed quantities only: cell from
    the injected pT and reconstructed eta (bin_by = "observed", what data can do, as FND6c) or from the pT
    before injection ("baseline", what the model side does at every theta); phi bin from the reconstructed phi
    of the positive muon; class from the |eta| groups of the reconstructed eta.  Charges: generator."""
    f, s, w = fsh(), fsh().stack(), model("Z")["w"]
    n = w["n"]
    if "center_fs" not in CACHE:
        CACHE["center_fs"] = s["L"].kernel_center(s["MC"], s["kernel"], w)
    center, ok_r = CACHE["center_fs"], w["rpt"] > 0.0
    r_fs = np.where(ok_r, w["gpt"] / np.where(ok_r, w["rpt"], 1.0) - 1.0, -2.0)
    r_inj = np.where(ok_r, f.corrected(r_fs, center, w["q"], w["pt"], w["eta"], w["phi"], par4(theta_star)), -2.0)
    good = r_inj > -1.0
    pt_b = w["gpt"] / (1.0 + np.where(good, r_inj if bin_by == "observed" else r_fs, 0.0))
    cells = np.asarray(f.RES["Z"]["cells"])
    cell = np.asarray(s["grid"].assign(pt_b[:n], w["reta"][:n], pt_b[n:], w["reta"][n:])["cell"], dtype=np.int64)
    row = np.searchsorted(cells, cell)
    row = np.where((row < cells.size) & (cells[np.minimum(row, cells.size - 1)] == cell), row, -1)
    pos1 = w["q"][:n] > 0
    phi_p = np.where(pos1, w["rphi"][:n], w["rphi"][n:])
    j = np.clip(np.floor((phi_p + np.pi) / (2.0 * np.pi / f.N_PHI)).astype(np.int64), 0, f.N_PHI - 1)
    g2 = np.minimum(f.group4(w["reta"]) // 2, 1)
    cls = 2 * np.where(pos1, g2[:n], g2[n:]) + np.where(pos1, g2[n:], g2[:n])
    ok = good[:n] & good[n:] & (row >= 0)
    return {"r": r_inj, "ch": np.cosh(w["reta"]), "sh": np.sinh(w["reta"]), "cdphi": np.cos(w["rphi"][:n] - w["rphi"][n:]),
            "bin": np.where(ok, (row * f.N_PHI + j) * 4 + cls, -1).astype(np.int32), "q": w["q"], "eta": w["eta"],
            "phi": w["phi"], "pos1": pos1, "center": center}


def pseudo_data_Z(theta_star, n_rep, seed, bin_by="observed"):
    """Pseudo-experiments for the Z from the FULL SIMULATION of world F (385,185 pairs) with theta_star injected.
    Each one is a resampling of the pairs with replacement (exact: n indices drawn uniformly, random numbers
    from numpy's default_rng([seed, b]) for pseudo-experiment b; the same seed gives the same resampling for
    every theta_star).  The model side uses the generator level of the SAME pairs, not resampled.
    Returns {"stats": (n_rep, 288, 3), "full": statistics of the sample as it is (288, 3), "loo": the same with
    each of fsh2's groups of pairs left out (groups, 288, 3), "pairs_bin": pairs per bin in the window}.
    Use flat({"Z": x}, used) to get vectors on the bins of the model."""
    f, w = fsh(), dict(model("Z")["w"])
    n, par0 = w["n"], fsh().par_zero()
    draw = fullsim_draw(theta_star, bin_by)
    w["w"] = np.ones(n)
    sm = f.sums("Z", w, {"draws": [draw], "sub": model("Z")["pre"]["sub"]}, par0)[0]
    full, _, loo = stats_loo("Z", sm)
    one, out = {"draws": [draw], "sub": np.zeros(n, dtype=np.int64)}, np.empty((n_rep,) + full.shape)
    for b in range(n_rep):
        w["w"] = np.bincount(np.random.default_rng([int(seed), b]).integers(0, n, n), minlength=n).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[b] = f.stats_of(f.sums("Z", w, one, par0)[0].sum(axis=0), f.RES["Z"]["m"])[0]
    return {"stats": out, "full": full, "loo": loo, "pairs_bin": sm.sum(axis=0)[:, 0]}


def pseudo_data_J(theta_star, n_rep, seed, n_draw=300, resample=True):
    """Pseudo-experiments for the J/psi.  There is NO full simulation of the J/psi: these are KERNEL draws of
    the same generator pairs as the model, with theta_star injected by the same formula.  They test the fit,
    not the kernel.  Random numbers independent of the model side: for pseudo-experiment b the pairs are
    resampled with replacement (unless resample is False) and given a new symmetry copy (rotation in phi,
    reflection of eta, swap of the charges) from default_rng([seed, b]) before fsh2.prepare is called with
    kernel seeds seed + 1000 b + k (k < n_draw <= 1000); seed must lie far from the model seed.
    The pairs carry weights; "pairs_bin" is (sum w)^2 / sum w^2 over the pair-draws of a bin.  That counts the
    n_draw draws of one generator pair as independent pairs, which they are not: with resampling the spread of
    the statistics is larger than cov / pairs_bin (the sample has only about 7,600 effective generator pairs).
    Returns {"stats": (n_rep, 144, 3), "pairs_bin": mean over the pseudo-experiments}."""
    f, w0 = fsh(), model("J")["w"]
    n, par = w0["n"], par4(theta_star)
    if n_draw > 1000 or abs(int(seed) - f.SEED) < 10 ** 6:
        raise ValueError("n_draw above 1000, or the seed is within a million of the model seed")
    out, n_eff = [], []
    for b in range(n_rep):
        rng, w = np.random.default_rng([int(seed), b]), dict(w0)
        w["w"] = w0["w"] * (np.bincount(rng.integers(0, n, n), minlength=n) if resample else 1.0)
        w["phi"] = (np.mod(w0["phi"] + np.tile(rng.uniform(0.0, 2.0 * np.pi, n), 2) + np.pi, 2.0 * np.pi) - np.pi).astype(np.float32)
        w["eta"] = (w0["eta"] * np.tile(rng.integers(0, 2, n) * 2 - 1, 2)).astype(np.float32)
        w["q"] = (w0["q"] * np.tile(rng.integers(0, 2, n) * 2 - 1, 2)).astype(np.int8)
        pre = f.prepare("J", w, n_draw, int(seed) + 1000 * b)
        sm = f.sums("J", w, pre, par)[0].sum(axis=0)
        w2 = dict(w)
        w2["w"] = w["w"] ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(f.stats_of(sm, f.RES["J"]["m"])[0])
            n_eff.append(sm[:, 0] ** 2 / f.sums("J", w2, pre, par)[0].sum(axis=0)[:, 0])
    return {"stats": np.array(out), "pairs_bin": np.nanmean(np.array(n_eff), axis=0)}


# ----------------------------------------------------------------------------- known answers without data
def self_test(seed=52210001, n_draw=2000):
    """Known answers on a synthetic problem (random J, C, prior; 60 statistics, 8 parameters).  Each item is
    [got, wanted, tolerance, pass]; for the two items that must EXCEED a limit it is [got, limit, None, pass].
    Needs no data and no setup()."""
    rng = np.random.default_rng(seed)
    n, k = 60, 8
    J, B = rng.standard_normal((n, k)), rng.standard_normal((n, n))
    C = B @ B.T / n + 0.5 * np.eye(n)
    sig, S0, L = np.exp(rng.uniform(-1.5, 1.0, k)), rng.standard_normal(n), np.linalg.cholesky(C)
    out = {}
    # (a) closed form by another route: least squares of the whitened statistics stacked on the prior rows
    th = sig * rng.standard_normal(k)
    S = S0 + J @ th + L @ rng.standard_normal(n)
    got, Li = fit(S, S0, J, C, sig), np.linalg.inv(L)
    aug = np.vstack([Li @ J, np.diag(1.0 / sig)])
    ref = np.linalg.lstsq(aug, np.concatenate([Li @ (S - S0), np.zeros(k)]), rcond=None)[0]
    d_th = float(np.max(np.abs(got["theta_hat"] - ref)) / np.max(np.abs(ref)))
    d_cov = float(np.max(np.abs(got["post_cov"] - np.linalg.inv(aug.T @ aug))) / np.max(got["post_cov"]))
    out["closed_form_theta"] = [d_th, 0.0, 1e-10, bool(d_th <= 1e-10)]
    out["closed_form_covariance"] = [d_cov, 0.0, 1e-10, bool(d_cov <= 1e-10)]
    # (b) no noise and a prior a million times wider: the injected values come back
    ex = fit(S0 + J @ th, S0, J, C, 1.0e6 * sig)
    d_ex = float(np.max(np.abs(ex["theta_hat"] - th)) / np.max(np.abs(th)))
    out["exact_recovery"] = [d_ex, 0.0, 1e-9, bool(d_ex <= 1e-9 and ex["chi2"] < 1e-12)]
    # (c) pseudo-data drawn from the model (truth from the prior, noise from C): pulls and p-values
    truth = sig * rng.standard_normal((n_draw, k))
    obs = S0 + truth @ J.T + rng.standard_normal((n_draw, n)) @ L.T
    fits = [fit(o, S0, J, C, sig) for o in obs]
    pulls = np.array([(r["theta_hat"] - t) / r["post_err"] for r, t in zip(fits, truth)])
    m_dev, s_dev = float(np.max(np.abs(pulls.mean(axis=0)))), float(np.max(np.abs(pulls.std(axis=0, ddof=1) - 1.0)))
    ks = float(sps.kstest([r["p_value"] for r in fits], "uniform").pvalue)
    out["pull_mean_worst"] = [m_dev, 0.0, 0.07, bool(m_dev <= 0.07)]
    out["pull_sd_worst"] = [s_dev, 0.0, 0.05, bool(s_dev <= 0.05)]
    out["p_value_uniform_ks"] = [ks, 0.01, None, bool(ks > 0.01)]
    self_test_iterated(out, rng, S0, J, C, sig)
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def self_test_iterated(out, rng, S0, J, C, sig):
    """(d) of self_test: statistics with a quadratic term, no noise, a very wide prior.  One fit is off by more
    than the tolerance (otherwise the item tests nothing); the iterated fit comes back to the injected values."""
    n, k = J.shape
    H = 0.3 * rng.standard_normal((n, k, k))
    H = H + H.transpose(0, 2, 1)
    t2 = 0.5 * rng.standard_normal(k)

    def stat_fn(t):
        return S0 + J @ t + 0.5 * np.einsum("ijk,j,k->i", H, t, t)

    def jac_fn(t):
        return J + np.einsum("ijk,k->ij", H, t)

    itr = fit_iterated(stat_fn(t2), C, 1.0e6 * sig, stat_fn, jac_fn, 20)
    first = float(np.max(np.abs(itr["path"][0]["theta_hat"] - t2) / itr["path"][0]["post_err"]))
    last = float(np.max(np.abs(itr["theta_hat"] - t2) / itr["post_err"]))
    out["iterated_first_fit_off"] = [first, 0.1, None, bool(first > 0.1 and itr["n_fits"] > 1)]
    out["iterated_recovery"] = [last, 0.0, 0.1, bool(itr["converged"] and last <= 0.1)]
