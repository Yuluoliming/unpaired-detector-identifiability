# -*- coding: utf-8 -*-
"""g3fit2 -- second version of the multi-parameter fit: model bins that follow theta, kernel-world pseudo-data,
and the fit that re-evaluates the statistics.

A library like g3fit.py (first version, unchanged), which it imports for the frozen load of fsh2.py, the
parameter order, the linear fit and the helpers.  Call setup(seed) first.  Everything about parameters,
statistics and the order of a vector of statistics is as in g3fit.py.

What is new
1. Bins that follow theta.  fsh2 fixes the bin of a model pair from the kernel pT at theta = 0 and takes the
   class from the generator eta.  Here every model pair is binned AFTER the layer has been applied with the
   theta that is evaluated, from reconstructed quantities only, as an observed sample is binned:
       cell   from the corrected pT of the two muons and their reconstructed eta (the anchor grid),
       class  2 * (group of the positive muon) + (group of the negative muon), groups from reconstructed |eta|,
       phi    bin of the reconstructed phi of the positive muon (12 bins).
   The kernel draws, symmetry copies, layer formula, windows, sums and statistics are fsh2's (fsh2.prepare,
   fsh2.corrected, fsh2.sums, fsh2.stats_of); only the bin index handed to fsh2.sums is new.
   set_mode(follow=False, class_from="generator") gives back fsh2's binning (for the known answers).
2. One fixed table of used bins (bins_table): made once at theta = 0, never changed with theta.
3. Pseudo-data binned as observed: from kernel draws of resampled generator pairs (the "kernel world") and
   from disjoint parts of the full simulation of world F.
4. fit_g3: one linear step, then S re-evaluated at theta_hat with J kept, until no parameter moves by more
   than 0.1 posterior errors.
"""
import math

import numpy as np

import g3fit as G

CACHE = {"follow": True, "class_from": "reconstructed"}      # modes and everything computed under them


# ----------------------------------------------------------------------------- set-up and modes
def setup(seed, n_rep=None):
    """Load fsh2 through g3fit.setup (same meaning of seed and n_rep).  Returns the frozen module."""
    return G.setup(seed, n_rep)


def set_mode(follow=True, class_from="reconstructed"):
    """follow: bins of the model follow theta (True) or stay those of theta = 0 as in fsh2 (False).
    class_from: "reconstructed" or "generator" eta for the class of a model pair.  Results are cached per mode."""
    if class_from not in ("reconstructed", "generator"):
        raise ValueError(class_from)
    CACHE["follow"], CACHE["class_from"] = bool(follow), class_from


def mode():
    return (CACHE["follow"], CACHE["class_from"])


def cached(key, make):
    key = (mode(),) + key
    if key not in CACHE:
        CACHE[key] = make()
    return CACHE[key]


# ----------------------------------------------------------------------------- the binning of a pair
def phi_bin(phi_pos):
    """Bin 0..11 of the reconstructed phi of the positive muon (as fsh2.prepare)."""
    n_phi = G.fsh().N_PHI
    return np.clip(np.floor((phi_pos + np.pi) / (2.0 * np.pi / n_phi)).astype(np.int64), 0, n_phi - 1).astype(np.int8)


def pair_class(res, eta, pos1):
    """Class of every pair from the eta of its 2n muons: 2 * group(positive) + group(negative) for the Z,
    0 for the J/psi.  Groups: |eta| < 1.2 and beyond (fsh2.group4 merged two by two)."""
    f, n = G.fsh(), pos1.size
    if f.N_CLS[res] == 1:
        return np.zeros(n, dtype=np.int8)
    g2 = np.minimum(f.group4(eta) // 2, 1)
    return (2 * np.where(pos1, g2[:n], g2[n:]) + np.where(pos1, g2[n:], g2[:n])).astype(np.int8)


def pair_bins(res, pt, eta, j, cls, good):
    """Bin index of every pair, -1 if not used: (row of the cell * 12 + phi bin) * classes + class.  The cell
    comes from the anchor grid (mean pT and mean |eta| of the two muons, each muon inside the grid's range).
    pt, eta, good: 2n muons (first muons, then second muons); j, cls: n pairs."""
    f, n = G.fsh(), j.size
    if ("lut", res) not in CACHE:
        lut = np.full(64, -1, dtype=np.int64)
        lut[np.asarray(f.RES[res]["cells"]) + 1] = np.arange(len(f.RES[res]["cells"]))
        CACHE[("lut", res)] = lut
    cell = np.asarray(f.stack()["grid"].assign(pt[:n], eta[:n], pt[n:], eta[n:])["cell"], dtype=np.int64)
    row = CACHE[("lut", res)][cell + 1]
    ok = good[:n] & good[n:] & (row >= 0)
    return np.where(ok, (row * f.N_PHI + j) * f.N_CLS[res] + cls, -1).astype(np.int32)


def extra(res):
    """What fsh2.prepare does not keep of its kernel draws and the binning needs: reconstructed eta of every
    muon, phi bin and class of every pair, per draw.  The kernel is drawn again with the symmetry copy that
    prepare stored and the same seed; the result must be identical to prepare's draw, else an error."""
    def make():
        f, m, out = G.fsh(), G.model(res), []
        s, w, n = f.stack(), m["w"], m["w"]["n"]
        for k, d in enumerate(m["pre"]["draws"]):
            wk = dict(w)
            wk.update({"q": d["q"], "eta": d["eta"], "phi": d["phi"]})
            kd = s["L"].kernel_draw(s["kernel"], wk, f.SEED + G.SEED_OFFSET[res] + k)
            if not (np.array_equal(kd["r"], d["r"]) and np.array_equal(np.cosh(kd["eta"]), d["ch"])
                    and np.array_equal(np.cos(kd["phi"][:n] - kd["phi"][n:]), d["cdphi"])):
                raise RuntimeError("draw {} of {} is not the draw of fsh2.prepare".format(k, res))
            out.append({"eta": kd["eta"], "j": phi_bin(np.where(d["pos1"], kd["phi"][:n], kd["phi"][n:])),
                        "generator": pair_class(res, d["eta"], d["pos1"]),
                        "reconstructed": pair_class(res, kd["eta"], d["pos1"])})
        return out
    if ("extra", res) not in CACHE:
        CACHE[("extra", res)] = make()
    return CACHE[("extra", res)]


def model_bins(res, k, par):
    """Bins of the pairs of model draw k after the layer with parameters par (fsh2's form): the layer formula
    is fsh2.corrected, a muon is valid as in fsh2 (kernel pT > 0 and corrected residual > -1)."""
    f, m, x = G.fsh(), G.model(res), extra(res)[k]
    d, w = m["pre"]["draws"][k], m["w"]
    rp = f.corrected(d["r"], d["center"], d["q"], w["pt"], d["eta"], d["phi"], par)
    good = (d["r"] > -1.5) & (rp > -1.0)
    pt = w["gpt"] / (1.0 + np.where(good, rp, 0.0))
    return pair_bins(res, pt, x["eta"], x["j"], x[CACHE["class_from"]], good)


def sums2(res, theta, draws=None):
    """fsh2.sums at theta with the bins of the current mode: (groups, bins, 9), weight per cell in the mass
    range, invalid pairs.  draws: indices of the model draws to use (default all)."""
    f, m, par = G.fsh(), G.model(res), G.par4(theta)
    ks = range(len(m["pre"]["draws"])) if draws is None else draws
    if CACHE["follow"]:
        sel = [dict(m["pre"]["draws"][k], bin=model_bins(res, k, par)) for k in ks]
    elif CACHE["class_from"] == "generator":
        sel = [m["pre"]["draws"][k] for k in ks]
    else:
        raise ValueError("bins that do not follow theta exist only with the class from the generator eta")
    return f.sums(res, m["w"], {"draws": sel, "sub": m["pre"]["sub"]}, par)


def baseline2(res):
    """Model at theta = 0 in the current mode: statistics, covariance for one pair, leave-one-group-out
    statistics, pairs per bin and per cell in one draw, and the statistics of every single draw."""
    def make():
        f, n_rep = G.fsh(), G.model(res)["n_rep"]
        sm, tot, bad = sums2(res, None)
        st, cov, loo = G.stats_loo(res, sm)
        with np.errstate(divide="ignore", invalid="ignore"):
            per = np.stack([f.stats_of(sums2(res, None, [k])[0].sum(axis=0), f.RES[res]["m"])[0] for k in range(n_rep)])
        return {"stats": st, "cov_pair": cov, "loo": loo, "n_invalid": int(bad), "per_draw": per,
                "weight_bin": sm.sum(axis=0)[:, 0] / n_rep, "weight_cell": tot / n_rep}
    return cached(("base", res), make)


# ----------------------------------------------------------------------------- the fixed table of bins
def pairs_per_bin2(res, size=1.0):
    """Expected pairs per bin of the fitted sample at theta = 0.  size: a number = that many times one draw
    of the model sample (1.0 is the 385,185 pairs of world F for the Z; 0.1 is a tenth of it), or "data"
    (fsh2's rule: data pairs of the cell shared among its bins as in the model)."""
    b = baseline2(res)
    wb, wc = b["weight_bin"], b["weight_cell"]
    if size == "data":
        n_cell = np.asarray(G.fsh().data_counts()[G.DATA_KEY[res]], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.repeat(n_cell / wc, wb.size // wc.size) * wb
    return float(size) * wb


def bins_table(which="Z", size=1.0):
    """THE table of used bins for a fitted sample of the given size: {"Z": mask, "J": mask}.  Rule (fsh2's):
    at least fsh2.N_MIN = 100 expected pairs in the fitted sample and a finite covariance, both at theta = 0.
    It is made once per (mode, resonance, size) and never depends on the theta that is evaluated: a pair
    that moves into a bin outside the table is not used, at any theta, in the model and in the pseudo-data."""
    def make(res):
        with np.errstate(invalid="ignore"):
            return (pairs_per_bin2(res, size) >= G.fsh().N_MIN) & np.isfinite(baseline2(res)["cov_pair"]).all(axis=(1, 2))
    return {res: cached(("table", res, size), lambda: make(res)) for res in which}


# ----------------------------------------------------------------------------- statistics, derivatives, covariance
def statistics2(theta, used):
    """All statistics of the model at theta on the bins of `used` (a bins_table), common random numbers."""
    f, t, per = G.fsh(), G.theta_array(theta), {}
    for res in used:
        if not np.any(t):
            per[res] = baseline2(res)["stats"]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                per[res] = f.stats_of(sums2(res, t)[0].sum(axis=0), f.RES[res]["m"])[0]
    return G.flat(per, used)


def jac12(res, t, cols):
    """Central differences around t with fsh2's steps, one of the twelve parameters at a time (so 2 evaluations
    per parameter, not the 4 of fsh2's four-group loop): (bins, 3, 12) and the changes with one group of
    pairs left out (groups, bins, 3, 12).  Columns not in cols stay zero."""
    f = G.fsh()
    nb = f.n_bins(res, "split")
    jac, dev = np.zeros((nb, 3, 12)), np.zeros((f.N_JK, nb, 3, 12))
    for p in cols:
        kind = G.names()[p].split("_")[0]
        h, side = f.STEP[kind] * f.STEP_RES[res].get(kind, 1.0), []
        for sign in (1.0, -1.0):
            tt = t.copy()
            tt[p] += sign * h
            with np.errstate(divide="ignore", invalid="ignore"):
                side.append(G.stats_loo(res, sums2(res, tt)[0]))
        jac[:, :, p] = (side[0][0] - side[1][0]) / (2.0 * h)
        dev[:, :, :, p] = (side[0][2] - side[1][2]) / (2.0 * h) - jac[:, :, p]
    return jac, dev


def jacobian2(theta0, used, cols=None, with_dev=False):
    """J (statistics, 12) at theta0 on the bins of `used`; cols: the parameters to differentiate (default all
    twelve).  with_dev: also the leave-one-group-out changes (groups, statistics, 12)."""
    t = G.theta_array(theta0)
    cols = tuple(range(12)) if cols is None else tuple(cols)
    jac, dev = {}, {}
    for res in used:
        jac[res], dev[res] = cached(("jac", res, tuple(float(v) for v in t), cols), lambda: jac12(res, t, cols))
        if not np.isfinite(jac[res][used[res]]).all():
            raise RuntimeError("{}: a used bin has a derivative that is not finite".format(res))
    return (G.flat(jac, used, 2), G.flat(dev, used, 2)) if with_dev else G.flat(jac, used, 2)


def covariance2(used, size=1.0):
    """Statistical covariance for a sample of the given size (see pairs_per_bin2): per bin the 3 x 3 covariance
    of one pair from the model moments at theta = 0, over the expected pairs of the bin.  Block-diagonal.
    size may be {"Z": .., "J": ..}.  No floors, no background factor, no model noise."""
    blocks = []
    for res, msk in used.items():
        b, idx = baseline2(res), np.flatnonzero(msk)
        nb = pairs_per_bin2(res, size[res] if isinstance(size, dict) else size)
        c = np.zeros((3 * idx.size, 3 * idx.size))
        for a, bi in enumerate(idx):
            c[3 * a:3 * a + 3, 3 * a:3 * a + 3] = b["cov_pair"][bi] / nb[bi]
        blocks.append(c)
    return G.sla.block_diag(*blocks)


def noise_rows(used, kind):
    """Rows D with D^T D an estimate of a covariance of the model statistics S0 (rank limited, to be propagated
    to the parameters with g3fit.fit(model_dev=D)).
    kind = "pairs": leave one of fsh2's 16 groups of pairs out; all model noise (generator pairs and draws).
    kind = "draws": spread of the single-draw statistics over the draws, / number of draws; the noise of the
        kernel draws and symmetry copies for the generator pairs as they are (what a kernel-world test sees)."""
    if kind == "pairs":
        n_jk = G.fsh().N_JK
        loo = G.flat({res: baseline2(res)["loo"] for res in used}, used)
        return math.sqrt((n_jk - 1.0) / n_jk) * (loo - loo.mean(axis=0))
    per = G.flat({res: baseline2(res)["per_draw"] for res in used}, used)
    if any(baseline2(res)["per_draw"].shape[0] != per.shape[0] for res in used):
        raise ValueError("the resonances have different numbers of draws: ask for them one at a time")
    return (per - per.mean(axis=0)) / math.sqrt(per.shape[0] * (per.shape[0] - 1.0))


# ----------------------------------------------------------------------------- pseudo-data, binned as observed
def observed_draw(res, w, r, eta_r, phi_r, center, theta_star):
    """One sample of reconstructed pairs with theta_star injected, as a 'draw' fsh2.sums accepts.  w: the
    generator side (q, pt as float32, gpt, eta, phi of 2n muons); r: residual pT_gen / pT_reco - 1 before
    injection (<= -1.5 marks an invalid muon); eta_r, phi_r: reconstructed angles; center: the kernel's centre.
    Injection: fsh2.corrected on r.  Bin: cell from the injected pT and eta_r, class from eta_r, phi bin from
    phi_r of the positive muon.  Charges are the generator's."""
    f, n = G.fsh(), w["n"]
    valid = r > -1.5
    r_inj = np.where(valid, f.corrected(r, center, w["q"], w["pt"], w["eta"], w["phi"], G.par4(theta_star)), -2.0)
    good = r_inj > -1.0
    pt = w["gpt"] / (1.0 + np.where(good, r_inj, 0.0))
    pos1 = w["q"][:n] > 0
    j = phi_bin(np.where(pos1, phi_r[:n], phi_r[n:]))
    return {"r": r_inj, "ch": np.cosh(eta_r), "sh": np.sinh(eta_r), "cdphi": np.cos(phi_r[:n] - phi_r[n:]),
            "bin": pair_bins(res, pt, eta_r, j, pair_class(res, eta_r, pos1), good), "q": w["q"], "eta": w["eta"],
            "phi": w["phi"], "pos1": pos1, "center": center}


def stats_of_draws(res, w, draws):
    """Statistics (bins, 3) and effective pairs per bin in the window, (sum w)^2 / sum w^2 over the pair-draws,
    of one pseudo-experiment made of `draws` (for unit weights: the number of pair-draws)."""
    f, pre = G.fsh(), {"draws": draws, "sub": np.zeros(w["n"], dtype=np.int64)}
    sm = f.sums(res, w, pre, f.par_zero())[0].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        st, n_eff = f.stats_of(sm, f.RES[res]["m"])[0], sm[:, 0]
        if not np.all(w["w"] == 1.0):
            n_eff = sm[:, 0] ** 2 / f.sums(res, dict(w, w=w["w"] ** 2), pre, f.par_zero())[0].sum(axis=0)[:, 0]
    return st, n_eff


def sub_world(w0, idx, rng=None, weights=True):
    """The generator side of the pairs idx of a world (pairs may repeat).  With rng: a new symmetry copy of
    every pair as in fsh2.prepare (rotation in phi, reflection of eta, and for the J/psi a swap of the charges)."""
    n0, n = w0["n"], idx.size
    two = np.concatenate([idx, n0 + idx])
    w = {"n": n, "w": w0["w"][idx] if weights else np.ones(n), "q": w0["q"][two], "pt": w0["pt"][two],
         "gpt": w0["gpt"][two], "eta": w0["eta"][two], "phi": w0["phi"][two]}
    if rng is not None:
        w["phi"] = (np.mod(w["phi"].astype(np.float64) + np.tile(rng.uniform(0.0, 2.0 * np.pi, n), 2) + np.pi,
                           2.0 * np.pi) - np.pi).astype(np.float32)
        w["eta"] = (w["eta"].astype(np.float64) * np.tile(rng.integers(0, 2, n) * 2 - 1, 2)).astype(np.float32)
    return w


def pseudo_data_kernel(res, theta_star, n_rep, seed, n_pairs=None, n_draw=1, resample=True):
    """Kernel-world pseudo-experiments.  For pseudo-experiment b, with numpy's default_rng([seed, b]):
    n_pairs generator pairs are drawn with replacement from the world of the resonance (default: as many as
    it has; resample=False takes every pair once instead).  Then n_draw times: every pair gets a new symmetry
    copy, the kernel is drawn with seed seed + b * n_draw + k (independent of the model side when seed lies
    far from the model seed), theta_star is injected and the pairs are binned as observed.
    Returns {"stats": (n_rep, bins, 3), "pairs_bin": (n_rep, bins) effective pair-draws in the window}."""
    f, w0 = G.fsh(), G.model(res)["w"]
    s, n0 = f.stack(), w0["n"]
    if abs(int(seed) - f.SEED) < 10 ** 6:
        raise ValueError("the seed is within a million of the model seed")
    out, cnt = [], []
    for b in range(n_rep):
        rng = np.random.default_rng([int(seed), b])
        idx = rng.integers(0, n0, n0 if n_pairs is None else int(n_pairs)) if resample else np.arange(n0)
        draws = []
        for k in range(n_draw):
            w = sub_world(w0, idx, rng)
            if f.CHARGE_SYMMETRIC[res]:
                w["q"] = (w["q"] * np.tile(rng.integers(0, 2, idx.size) * 2 - 1, 2)).astype(np.int8)
            kd = s["L"].kernel_draw(s["kernel"], w, int(seed) + b * n_draw + k)
            draws.append(observed_draw(res, w, kd["r"], kd["eta"], kd["phi"],
                                       s["L"].kernel_center(s["MC"], s["kernel"], w), theta_star))
        st, nb = stats_of_draws(res, w, draws)
        out.append(st)
        cnt.append(nb)
    return {"stats": np.array(out), "pairs_bin": np.array(cnt)}


def pseudo_data_Z_kernel(theta_star, n_rep, seed, n_pairs=None, n_draw=1):
    """Kernel-world pseudo-experiments for the Z: see pseudo_data_kernel.  Default size: the 385,185 pairs of
    world F, one kernel draw per pair."""
    return pseudo_data_kernel("Z", theta_star, n_rep, seed, n_pairs, n_draw)


def pseudo_data_Z_parts(theta_star, n_parts, seed):
    """Independent pseudo-experiments from the FULL SIMULATION of world F: the pairs are cut into n_parts
    disjoint parts (a permutation from default_rng(seed), part p takes every n_parts-th pair from p on); each
    part is one pseudo-experiment, theta_star injected on the full-simulation residual, binned as observed.
    The same seed gives the same parts for every theta_star.  Returns as pseudo_data_kernel."""
    f, w0 = G.fsh(), G.model("Z")["w"]
    s, n0 = f.stack(), w0["n"]
    if "center_fs" not in CACHE:
        CACHE["center_fs"] = s["L"].kernel_center(s["MC"], s["kernel"], w0)
    ok = w0["rpt"] > 0.0
    r_fs = np.where(ok, w0["gpt"] / np.where(ok, w0["rpt"], 1.0) - 1.0, -2.0)
    perm, out, cnt = np.random.default_rng(int(seed)).permutation(n0), [], []
    for p in range(n_parts):
        idx = np.sort(perm[p::n_parts])
        two = np.concatenate([idx, n0 + idx])
        w = sub_world(w0, idx)
        draw = observed_draw("Z", w, r_fs[two], w0["reta"][two], w0["rphi"][two], CACHE["center_fs"][two], theta_star)
        st, nb = stats_of_draws("Z", w, [draw])
        out.append(st)
        cnt.append(nb)
    return {"stats": np.array(out), "pairs_bin": np.array(cnt)}


# ----------------------------------------------------------------------------- the fit
def fit_g3(S_obs, S0, J0, C, prior_sigma, stat_fn, jac_fn=None, recompute_j=False, max_fits=5, tol=0.1):
    """The fit of the second version.  Fit 1 is the linear step with S0 and J0 (theta = 0).  Every later fit
    re-evaluates S at the last theta_hat with stat_fn and keeps J (g3fit.fit with S0 = S(theta_k) - J theta_k,
    so the prior stays centred at zero).  It stops when no parameter moved by more than tol posterior errors,
    or after max_fits fits; then "converged" is False and the caller must list the case, not drop it.
    recompute_j: J is computed once more, with jac_fn, at the theta_hat of fit 1 and kept from then on (for
    injections beyond one prior width).  Returns the last fit plus converged, n_fits, path, J."""
    sig = np.asarray(prior_sigma, dtype=np.float64)
    theta, S, J, path, res = np.zeros(sig.size), S0, J0, [], None
    for it in range(int(max_fits)):
        if it > 0:
            S = stat_fn(theta)
            if it == 1 and recompute_j:
                J = jac_fn(theta)
        res = G.fit(S_obs, S - J @ theta, J, C, sig)
        move = float(np.max(np.abs(res["theta_hat"] - theta) / res["post_err"]))
        path.append({"fit": it + 1, "theta_hat": res["theta_hat"].copy(), "max_move_in_errors": move, "chi2": res["chi2"]})
        theta = res["theta_hat"]
        if move < tol:
            break
    res = dict(res)
    res.update({"converged": bool(path[-1]["max_move_in_errors"] < tol), "n_fits": len(path), "path": path, "J": J})
    return res


def expected_centre(res, theta_star):
    """m = Sigma F theta_star: where the posterior centre is expected when theta_star is injected and the
    statistics are linear (Sigma: posterior covariance, F = J^T C^-1 J: information of the data).  The pull of
    the pre-registration is (theta_hat - m) / sigma; (m - theta_star) / sigma is the shift made by the prior.
    For a fixed theta_star the covariance of theta_hat is Sigma F Sigma, so the pull has variance
    diag(Sigma F Sigma) / diag(Sigma), below 1 where the prior matters (1 - rho^2 for one parameter)."""
    return res["post_cov"] @ res["info"] @ np.asarray(theta_star, dtype=np.float64)


# ----------------------------------------------------------------------------- known answers without data
def self_test(seed=62310001, n_draw=2000):
    """Known answers of what is new in the fit, on synthetic statistics; items [got, wanted, tolerance, pass]
    ([got, limit, None, pass] where the item must exceed a limit).  Needs no data and no setup()."""
    rng = np.random.default_rng(seed)
    n, k = 60, 8
    out = {}
    # (a) independent parameters: the prior moves the centre by rho^2 of the injected value
    Jd, sig = np.vstack([np.diag(rng.uniform(0.5, 2.0, k)), np.zeros((n - k, k))]), np.exp(rng.uniform(-1.0, 1.0, k))
    th = sig * rng.standard_normal(k)
    r = G.fit(Jd @ th, np.zeros(n), Jd, np.eye(n), sig)
    rho2 = (r["post_err"] / sig) ** 2
    d_a = float(np.max(np.abs(r["theta_hat"] - (1.0 - rho2) * th)) / np.max(np.abs(th)))
    d_m = float(np.max(np.abs(expected_centre(r, th) - r["theta_hat"])) / np.max(np.abs(th)))
    out["shrinkage_is_rho_squared"] = [d_a, 0.0, 1e-12, bool(d_a <= 1e-12)]
    out["expected_centre_no_noise"] = [d_m, 0.0, 1e-12, bool(d_m <= 1e-12)]
    # (b) correlated problem, fixed truth, noise from C: pull against the expected centre
    J, B = rng.standard_normal((n, k)), rng.standard_normal((n, n))
    C = B @ B.T / n + 0.5 * np.eye(n)
    L, S0 = np.linalg.cholesky(C), rng.standard_normal(n)
    fits = [G.fit(S0 + J @ th + L @ rng.standard_normal(n), S0, J, C, sig) for _ in range(n_draw)]
    m, cov, F = expected_centre(fits[0], th), fits[0]["post_cov"], fits[0]["info"]
    pull = np.array([(q["theta_hat"] - m) / q["post_err"] for q in fits])
    want_sd = np.sqrt(np.diag(cov @ F @ cov) / np.diag(cov))
    d_mean, d_sd = float(np.max(np.abs(pull.mean(axis=0)))), float(np.max(np.abs(pull.std(axis=0, ddof=1) - want_sd)))
    out["pull_mean_against_centre"] = [d_mean, 0.0, 0.07, bool(d_mean <= 0.07)]
    out["pull_sd_is_sqrt_of_one_minus_prior_share"] = [d_sd, 0.0, 0.05, bool(d_sd <= 0.05)]
    out["expected_pull_sd_is_visibly_below_one"] = [float(1.0 - want_sd.min()), 0.05, None, bool(want_sd.min() < 0.95)]
    # (c) statistics with a quadratic term, J kept: comes back; with too few fits it says so
    H = 0.2 * rng.standard_normal((n, k, k))
    H, t2 = H + H.transpose(0, 2, 1), 0.4 * rng.standard_normal(k)

    def stat_fn(t):
        return S0 + J @ t + 0.5 * np.einsum("ijk,j,k->i", H, t, t)

    a = fit_g3(stat_fn(t2), S0, J, C, 1.0e6 * sig, stat_fn)
    miss = float(np.max(np.abs(a["theta_hat"] - t2) / a["post_err"]))
    first = float(np.max(np.abs(a["path"][0]["theta_hat"] - t2) / a["post_err"]))
    out["first_fit_off"] = [first, 0.1, None, bool(first > 0.1 and a["n_fits"] > 1)]
    out["kept_J_recovery"] = [miss, 0.0, 0.1, bool(a["converged"] and miss <= 0.1)]
    b = fit_g3(stat_fn(t2), S0, J, C, 1.0e6 * sig, stat_fn, max_fits=1)
    out["non_convergence_is_reported"] = [float(b["converged"]), 0.0, 0.0, bool(not b["converged"] and b["n_fits"] == 1)]
    c = fit_g3(stat_fn(t2), S0, J, C, 1.0e6 * sig, stat_fn, jac_fn=lambda t: J + np.einsum("ijk,k->ij", H, t), recompute_j=True)
    miss_c = float(np.max(np.abs(c["theta_hat"] - t2) / c["post_err"]))
    out["recomputed_J_recovery"] = [miss_c, 0.0, 0.1, bool(c["converged"] and miss_c <= 0.1)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out
