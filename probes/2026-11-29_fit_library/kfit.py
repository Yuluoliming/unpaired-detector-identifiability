# -*- coding: utf-8 -*-
"""The twelve-parameter likelihood on the data side: the kernel world's window moments, the layer's background.

What is fitted, per resonance, in one joint fit:
  * twelve physics parameters theta in fsh2's order (a, kappa, c, s, d, eps for the barrel group |eta| < 1.2,
    then the same six for the endcap group) -- cell moments are the kernel's theta = 0 values plus the twelve
    numerical derivatives ktheta_full.json holds;
  * one overall signal yield L, with the model's relative yields M_c(theta) normalised to one;
  * per cell a multiplicative deviation delta_c with a Gaussian prior of width SIG_DELTA (free luminosity, as
    decided: N_m,c = L * M_c(theta) * (1 + delta_c));
  * per cell the layer's three nuisance parameters (N_c, k0, k1), with the layer's own rows.

Rows per cell: the control bins (weight sqrt(max(dc,1) + (k sw)^2)), the window's total and its three moments
as one 4x4 block whitened by bg_like.window_cov, and the tail prior (N_c - N_m) / max(0.20 N_m0, 1).
Prior rows: theta_k / PRIOR_k and (N_m,c / (L M_c) - 1) / SIG_DELTA, L = sum of the cell yields.

Known answers, written before the run (2026-11-29 06:05 PST):
  L1  with the truth at theta = 0 and toys drawn by bg_joint.gen from the model's own moments, the twelve pull
      widths are 0.90 to 1.10 at T = 100 (the width's own statistical error is 7 per cent) and the means lie
      within +-0.30;
  L2  the fit recovers the injected background: the per-cell k0, k1, N_c pulls are within +-2 for every cell
      (reported, not judged);
  L3  an injection of the six barrel parameters at three prior sigma returns them within 1.5 pull of the truth;
  L4  on the real data the chi2/ndf is near one (reported, not judged): the whitening is a measured covariance,
      so a large chi2 would mean the model's shape disagrees with the data rather than a broken likelihood.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL
import bg_like as L
import bg_joint as J8

CELLS = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
MRES = {"Z": 91.1876, "J": 3.0969}
VM = {"Z": 2.56, "J": 9.0e-4}
Q2 = 0.01
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
SIG_DELTA = {"Z": 0.20, "J": 0.30}
# The window mean row carries a model-side systematic, not only counting noise.  The kernel world's own
# per-cell window mean sits away from the data by a few MeV on J/psi and by tens of MeV on Z; with the row 0.09
# to 0.44 MeV wide on J/psi the fit absorbs that with sub-MeV shifts of a_g0 and a_g1 and lets eps_g0 run to six
# times its prior (kfloor.py).  MEAN_FLOOR[n] is added in quadrature to the mean row's variance, which is the
# same thing as profiling a per-cell Gaussian nuisance of that width.  The rule adopted 2026-11-29: the floor is
# the largest |model - data| window mean measured at the reference point theta = 0 for that resonance, i.e. the
# discrepancy the model shows when nothing is fitted.  kbase_mix.py measures it against the same mixture the
# likelihood predicts (signal + k x template); comparing the signal alone with the data's mixture
# (kbase_vs_data.py) charges the background's off-centre mean to the model and gives 3.64 / 144.32 MeV instead.
MEAN_FLOOR = {"Z": 0.0, "J": 0.0}
MEAN_FLOOR_MEASURED = {"Z": 0.09066, "J": 0.00267}
LAYER = os.path.join(ROOT, "probes", "2026-11-29_background_layer")


def layer_arrays():
    return J8.load()


def model(res):
    alt = os.environ.get("KF_J_MODEL") if res == "J" else None
    if alt:
        blob = json.load(open(os.path.join(HERE, alt), encoding="utf-8"))
        t0, th = blob["theta0"], blob["d"]
    else:
        t0 = json.load(open(os.path.join(HERE, "kbackend_theta0.json"), encoding="utf-8"))["cells"][res]["moments"]
        th = json.load(open(os.path.join(HERE, "ktheta_full.json"), encoding="utf-8"))["res"][res]["d"]
    base, der, S = {}, {}, {}
    for c in CELLS[res]:
        b = t0[str(c)]
        base[c] = {"n": b["n"], "fw": b["fw"], "mean": b["mean"], "var": b["var"], "charge": b["charge"]}
        S[c] = b["n"] / b["fw"]
        der[c] = {k: th[str(k)][str(c)] for k in range(12)}
    return base, der, S


def data_four(res):
    """The data's four numbers per cell, from cache.npz's OS sums (window bins, unbiased variance)."""
    z = np.load(os.path.join(LAYER, "cache.npz"))
    c, win, lo, hi, x = BL.masks(res)
    iw = np.flatnonzero(win)
    out = {}
    for i, cell in enumerate(BL.SETUP[res]["cells"]):
        h = z["os_" + res][i]
        n = float(h[0][iw].sum())
        s1 = float(h[1][iw].sum())
        s2 = float(h[2][iw].sum())
        q1 = float(h[5][iw].sum())
        mean = MRES[res] + s1 / n
        var = (s2 - s1 * s1 / n) / max(n - 1.0, 1.0)
        out[cell] = {"n_tot": n, "mom": np.array([mean, var, q1 / n])}
    return out


def model_moments(theta, res, base, der, S):
    cells = CELLS[res]
    fw = {c: base[c]["fw"] + sum(der[c][k]["fw"] * theta[k] for k in range(12)) for c in cells}
    mean = {c: base[c]["mean"] + sum(der[c][k]["mean"] * theta[k] for k in range(12)) for c in cells}
    var = {c: base[c]["var"] + sum(der[c][k]["var"] * theta[k] for k in range(12)) for c in cells}
    chg = {c: base[c]["charge"] + sum(der[c][k]["charge"] * theta[k] for k in range(12)) for c in cells}
    # the relative *full-range* yields do not carry fw: the window's share of a cell is fw(theta) itself, and it is
    # applied where the window count is formed.  Normalising here with one power of fw and then multiplying by fw
    # again made the window count go as fw^2, which tilted theta (the first version pulled kappa by 2 to 3 sigma).
    m = {c: S[c] for c in cells}
    tot = sum(m.values())
    m = {c: m[c] / tot for c in cells}
    return fw, mean, var, chg, m


def unpack(par, res):
    """theta, the total yield L (a sum, not a parameter), and the per-cell block [N_m, N_c, k0, k1].

    N_m is carried directly.  Writing it as L*(1+delta_c) with L a free parameter makes the likelihood exactly
    degenerate along the ridge L -> L(1+e), delta_c -> delta_c - e: the data fixes only the product, so the
    curvature along the ridge comes from the delta priors alone and is 1e-12 in absolute units.  Gauss-Newton
    then crawls (chi2/ndf 0.5 after 200 iterations, pulls 0.5 to 0.9 wide, sums still 0.6 sigma from their
    fixed point after 120 iterations).  The design (free luminosity, per-cell deviations) is the same in this
    parameterisation; the model shares enter through the prior row that penalises N_m,c/(L*M_c) - 1.
    """
    cells = CELLS[res]
    theta = par[:12]
    i, out = 12, {}
    for c in cells:
        out[c] = par[i:i + 4]
        i += 4
    Lr = sum(float(out[c][0]) for c in cells)
    return theta, Lr, out


def residuals(par, res, recs, data, base, der, S, N_m0, C4=None, sig_delta=None, sd_ctrl=None, with_prior=True):
    """with_prior=False leaves out the twelve prior rows: a joint fit of two resonances shares one theta and must
    carry its prior once (frozen text 6.3), so exactly one block keeps them (2026-12-02; before that both did)."""
    cells = CELLS[res]
    sd = SIG_DELTA[res] if sig_delta is None else sig_delta
    theta, Lr, per = unpack(par, res)
    fw, mean, var, chg, M = model_moments(theta, res, base, der, S)
    out = []
    for k, c in enumerate(cells):
        rec, dat = recs[k], data[c]
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv_c = k0 + k1 * rec["xc"]
        if sd_ctrl is None:
            sdc = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
        else:
            sdc = sd_ctrl[k]
        out.extend(list((dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sdc))
        p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        if C4 is None:
            C4c = L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=MRES[res], q2_m=Q2)
            Lh = J8._safe_chol(C4c)
        else:
            Lh = C4[k]
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                       dat["mom"][2] - p["charge"]])
        out.extend(list(np.linalg.solve(Lh, d4)))
        sig = max(L.TAIL_SIGMA * N_m0[c], 1.0)
        out.append((N_c - N_m) / sig)
    if with_prior:
        out.extend(list(theta / PRIOR))
    for c in cells:
        out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd)
    return np.array(out)


def whiteners(par, res, recs, data, base, der, S):
    cells = CELLS[res]
    theta, Lr, per = unpack(par, res)
    fw, mean, var, chg, M = model_moments(theta, res, base, der, S)
    out = []
    for c in cells:
        rec = recs[CELLS[res].index(c)]
        N_m, N_c, k0, k1 = per[c]
        C4c = np.array(L.window_cov(rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1,
                                     m_res=MRES[res], q2_m=Q2), float)
        if MEAN_FLOOR[res]:
            C4c[1, 1] += MEAN_FLOOR[res] ** 2
        out.append(J8._safe_chol(C4c))
    return out


def steps_of(par, res):
    cells = CELLS[res]
    st = np.zeros(par.size)
    st[:12] = 1e-3 * PRIOR
    i = 12
    for c in cells:
        st[i] = 1e-4 * max(abs(par[i]), 1.0)
        st[i + 1] = 1e-4 * max(abs(par[i + 1]), 1.0)
        st[i + 2] = 1e-4 * max(abs(par[i + 2]), 1e-3)
        st[i + 3] = 1e-4 * max(abs(par[i + 3]), 1e-4)
        i += 4
    return st


def scaled_cov(A, rcond=1e-12):
    """Inverse of J^T J with the columns put on one scale first.

    L (~5e6) and the per-cell normalisations delta (~0.2) are exactly degenerate: the data fixes only
    L*(1+delta_c).  The curvature along that ridge is set by the delta priors and is 1e-12 in absolute L
    units, far under the default pinv cutoff of 1e-15*max(singular value) ~ 1e-6, so a plain pinv silently
    returns a sigma of 6e-10 for L.  Scaling by the column norms keeps the ridge and gives the 9 per cent
    the priors imply.
    """
    s = np.sqrt(np.maximum(np.diag(A), 1e-300))
    B = A / np.outer(s, s)
    return np.linalg.pinv(B, rcond=rcond) / np.outer(s, s)


def _jac(par, res, recs, data, base, der, S, N_m0, C4, sig_delta=None):
    st = steps_of(par, res)
    r0 = residuals(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        pp, pm = par.copy(), par.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (residuals(pp, res, recs, data, base, der, S, N_m0, C4, sig_delta)
                   - residuals(pm, res, recs, data, base, der, S, N_m0, C4, sig_delta)) / (2 * st[j])
    return J


def fit(par0, res, recs, data, base, der, S, N_m0, iters=40, tol=1e-8, sig_delta=None):
    cells = CELLS[res]
    par = np.array(par0, dtype=float)
    C4 = whiteners(par, res, recs, data, base, der, S)
    st = steps_of(par, res)
    hist, last, cov = [], None, None
    for it in range(iters):
        r0 = residuals(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
        J = _jac(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
        # the normal equations are hopelessly ill-conditioned here (L ~ 1e6 next to theta ~ 1e-3), and a plain
        # solve crawls: the QR step on the Jacobian itself is what converges (the first version left chi2 at 23
        # after 150 iterations on noise-free pseudodata).
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        A = J.T @ J
        cov = scaled_cov(A)
        par = par + d
        last = d
        hist.append(float(r0 @ r0))
        scale = np.sqrt(np.maximum(np.diag(cov), 1e-300))
        if np.max(np.abs(d) / scale) < tol:
            break
    r0 = residuals(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
    # The errors are quoted from the whitening frozen at the SOLUTION, not at the start: the covariance is an
    # input to this likelihood (it is built from the model's own moments), so holding it at a point far from the
    # answer makes the residuals look small and the errors large (K9: the (a, s) fit was 1.047 once refrozen at
    # the fit point and 0.516 when the whitening kept following the parameters). One extra Jacobian, no refit.
    C4s = whiteners(par, res, recs, data, base, der, S)
    Js = _jac(par, res, recs, data, base, der, S, N_m0, C4s, sig_delta)
    rs = residuals(par, res, recs, data, base, der, S, N_m0, C4s, sig_delta)
    covs = scaled_cov(Js.T @ Js)
    return {"par": par, "cov": cov, "chi2": float(r0 @ r0), "nrow": int(r0.size),
            "ndf": int(r0.size - par.size), "iters": it + 1, "hist": hist,
            "cov_sol": covs, "chi2_sol": float(rs @ rs),
            "last_over_sigma": float(np.max(np.abs(last) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))}


def fit2(par0, res, recs, data, base, der, S, N_m0, iters=40, tol=1e-8, sig_delta=None):
    """Fit, freeze the whitening at the first solution, fit again, and quote the errors from that same whitening.

    The estimator and the metric have to be two statements about the same covariance.  When the fit keeps the
    covariance of the starting point and the errors are read off the covariance of the solution, the pulls come
    out 0.5 to 0.9 wide (closure, Z, 60 toys): the metric that generated the scatter is not the metric in the
    quoted sigma.  K9 named the cure for the (a, s) fit -- freeze at the minimum -- and this is that, done twice.
    """
    o1 = fit(par0, res, recs, data, base, der, S, N_m0, iters, tol, sig_delta)
    par = o1["par"].copy()
    C4 = whiteners(par, res, recs, data, base, der, S)
    st = steps_of(par, res)
    cov = o1["cov"]
    for it in range(iters):
        r0 = residuals(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
        J = _jac(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = scaled_cov(J.T @ J)
        par = par + d
        if np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))) < tol:
            break
    r = residuals(par, res, recs, data, base, der, S, N_m0, C4, sig_delta)
    return {"par": par, "cov": o1["cov"], "cov_sol": cov, "chi2": o1["chi2"], "chi2_sol": float(r @ r),
            "nrow": int(r.size), "ndf": int(r.size - par.size), "iters": o1["iters"] + it + 1,
            "hist": o1["hist"], "stage1": o1["par"].tolist(),
            "last_over_sigma": float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))}


def start(res, recs, data, base, sigma=0.5, rng=None, truth=None):
    cells = CELLS[res]
    rng = rng or np.random.default_rng(0)
    theta = np.zeros(12) if truth is None else np.array(truth, float)
    Lr = sum(float(r["fit"]["N_m"]) for r in recs)
    par = np.array(theta, float)
    for c, r in zip(cells, recs):
        par = np.concatenate([par, [float(r["fit"]["N_m"]), float(r["fit"]["N_c"]),
                                    float(r["fit"]["k0"]), float(r["fit"]["k1"])]])
    if sigma:
        for k, c in enumerate(cells):
            par[12 + 4 * k] *= 1.0 + sigma * SIG_DELTA[res] * rng.normal()
        par[:12] += sigma * PRIOR * rng.normal(size=12)
    return par


def toy(recs, res, base, der, S, rng, theta_true, par_start, N_m0, nobg=False):
    cells = CELLS[res]
    fw, mean, var, chg, M = model_moments(np.array(theta_true, float), res, base, der, S)
    Lr = sum(float(r["fit"]["N_m"]) for r in recs)
    data, per = {}, {}
    for k, (c, rec) in enumerate(zip(cells, recs)):
        k0, k1 = float(rec["fit"]["k0"]), float(rec["fit"]["k1"])
        N_m = float(par_start[12 + 4 * k])
        N_c = N_m            # the tail's truth is the model's own full-range yield: a self-consistent closure
        if nobg:
            N_c, k0, k1 = 0.0, 0.0, 0.0
        a = mean[c] - J8.MM[res]
        s = np.sqrt(var[c] / VM[res])
        N_gen = N_m * fw[c] / float(rec["fw"].sum())
        d = J8.gen(rec, res, rng, N_gen, N_c, k0, k1, a, s)
        d["dc"] = d["dc"]
        data[c] = d
        per[c] = np.array([N_m, N_c, k0, k1])
    return data


def toy_gauss(recs, res, base, der, S, rng, par_truth):
    """Pseudodata drawn from the likelihood itself: Gaussian four numbers with window_cov, Poisson control bins."""
    cells = CELLS[res]
    theta, Lr, per = unpack(par_truth, res)
    fw, mean, var, chg, M = model_moments(theta, res, base, der, S)
    out = {}
    for c, rec in zip(cells, recs):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        mu_c = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        ns = float(os.environ.get("KF_NOISE", "1"))
        out[c] = {"dc": rng.poisson(mu_c).astype(float) if ns > 0 else np.round(mu_c)}
        p4 = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=MRES[res])
        C4 = L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=MRES[res], q2_m=Q2)
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
        ns = float(os.environ.get("KF_NOISE", "1"))
        draw = mu4 + ns * (J8._safe_chol(C4) @ rng.normal(size=4))
        out[c]["n_tot"] = float(draw[0])
        out[c]["mom"] = draw[1:]
    return out


def truth_par(recs, res, base, der, S):
    fw0, mean0, var0, chg0, M0 = model_moments(np.zeros(12), res, base, der, S)
    Lr = sum(float(r["fit"]["N_m"]) for r in recs)
    par = np.zeros(12)
    for c, r in zip(CELLS[res], recs):
        par = np.concatenate([par, [Lr * M0[c], Lr * M0[c],
                                    float(r["fit"]["k0"]), float(r["fit"]["k1"])]])
    return par


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="Z")
    ap.add_argument("--toys", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", default="")
    ap.add_argument("--sig-delta", type=float, default=None)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--from-truth", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--nobg", action="store_true")
    ap.add_argument("--check-four", type=int, default=0)
    ap.add_argument("--gauss", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-2)
    ap.add_argument("--mean-floor", default="none",
                    help="'measured' for the adopted model-side mean systematic, a number in GeV, or 'none'")
    a = ap.parse_args()
    if a.mean_floor == "measured":
        MEAN_FLOOR[a.res] = MEAN_FLOOR_MEASURED[a.res]
    elif a.mean_floor != "none":
        MEAN_FLOOR[a.res] = float(a.mean_floor)
    print("mean-row floor %.5f GeV (%s)" % (MEAN_FLOOR[a.res], a.mean_floor), flush=True)
    recs_all = layer_arrays()
    recs = recs_all[a.res]
    base, der, S = model(a.res)
    data = data_four(a.res)
    for c, r in zip(CELLS[a.res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(CELLS[a.res], recs)}
    for c in CELLS[a.res]:
        print("cell", c, "data n", data[c]["n_tot"], "mom", data[c]["mom"], "layer dw", None, flush=True)
    if a.check_four:
        rng = np.random.default_rng(a.seed)
        fw0, mean0, var0, chg0, M0 = model_moments(np.zeros(12), a.res, base, der, S)
        Lr = sum(float(r["fit"]["N_m"]) for r in recs)
        par0 = start(a.res, recs, data, base, sigma=0.0)
        acc = np.zeros((len(CELLS[a.res]), 4))
        for t in range(a.check_four):
            d = toy(recs, a.res, base, der, S, rng, np.zeros(12), par0, N_m0)
            i = 13
            for k, (c, rec) in enumerate(zip(CELLS[a.res], recs)):
                N_m = Lr * M0[c]
                N_mw = fw0[c] * N_m
                p4 = L.predict(rec, N_mw, mean0[c], var0[c], chg0[c], float(rec["fit"]["k0"]),
                               float(rec["fit"]["k1"]), m_res=MRES[a.res])
                C4 = L.window_cov(rec, N_mw, mean0[c], var0[c], chg0[c], float(rec["fit"]["k0"]),
                                  float(rec["fit"]["k1"]), m_res=MRES[a.res], q2_m=Q2)
                pred_w = N_mw + float(rec["fit"]["k0"]) * float(rec["sw"].sum()) + \
                    float(rec["fit"]["k1"]) * float((rec["xw"] * rec["sw"]).sum())
                dd = np.array([d[c]["n_tot"] - pred_w, d[c]["mom"][0] - p4["mean"],
                               d[c]["mom"][1] - p4["var"], d[c]["mom"][2] - p4["charge"]])
                acc[k] += dd / np.sqrt(np.maximum(np.diag(C4), 1e-300))
        acc /= a.check_four
        for k, c in enumerate(CELLS[a.res]):
            print("cell", c, "mean pull", np.round(acc[k], 2), flush=True)
        return
    if a.toys == 0:
        par0 = start(a.res, recs, data, base, sigma=0.0)
        out = fit2(par0, a.res, recs, data, base, der, S, N_m0, iters=a.iters, tol=a.tol, sig_delta=a.sig_delta)
        print("hist", [round(h, 3) for h in out["hist"][::max(1, out["iters"] // 10)]])
        print("fitted", out["par"][:12], "chi2", out["chi2"], "ndf", out["ndf"], "iters", out["iters"],
              "last/sig", out["last_over_sigma"], flush=True)
        for tag, key in (("start", "cov"), ("solution", "cov_sol")):
            sg = np.sqrt(np.maximum(np.diag(out[key]), 1e-300))
            print("-- sigma from the whitening frozen at the %s" % tag, flush=True)
            for k in range(12):
                print("   %-9s %12.5g +/- %9.3g   (%.3f of the prior)" % (NAMES[k], out["par"][k], sg[k],
                                                                          sg[k] / PRIOR[k]), flush=True)
            nc = len(CELLS[a.res])
            Lv = float(np.sum(out["par"][12:12 + 4 * nc:4]))
            i_nm = np.arange(12, 12 + 4 * nc, 4)
            sL = float(np.sqrt(max(out[key][np.ix_(i_nm, i_nm)].sum(), 1e-300)))
            print("   L %.6g +/- %.3g  (sum of the cell yields)" % (Lv, sL), flush=True)
        print("chi2_sol", round(out["chi2_sol"], 3), "ndf", out["ndf"], "ratio",
              round(out["chi2_sol"] / out["ndf"], 3), flush=True)
        if a.out:
            json.dump({"res": a.res, "par": out["par"].tolist(), "names": NAMES,
                       "sigma_start": np.sqrt(np.diag(out["cov"])).tolist(),
                       "sigma_sol": np.sqrt(np.diag(out["cov_sol"])).tolist(),
                       "cov_sol": out["cov_sol"].tolist(), "cov_start": out["cov"].tolist(),
                       "chi2": out["chi2"], "chi2_sol": out["chi2_sol"], "ndf": out["ndf"],
                       "iters": out["iters"], "prior": PRIOR.tolist()},
                      open(a.out, "w"), indent=1)
            print("wrote", a.out)
    else:
        rng = np.random.default_rng(a.seed)
        pulls, rows = [], []
        for t in range(a.toys):
            par0 = start(a.res, recs, data, base, sigma=0.0)          # the same cold start the data fit uses
            if a.gauss:
                d = toy_gauss(recs, a.res, base, der, S, rng, truth_par(recs, a.res, base, der, S))
            else:
                d = toy(recs, a.res, base, der, S, rng, np.zeros(12), par0, N_m0, nobg=a.nobg)
            o = fit2(par0, a.res, recs, d, base, der, S, N_m0, iters=a.iters, tol=a.tol, sig_delta=a.sig_delta)
            if a.diag and t == 0:
                rr = residuals(par0, a.res, recs, d, base, der, S, N_m0, None, a.sig_delta)
                nctrl = sum(r["dc"].size for r in recs)
                print("diag chi2 at start:", round(float(rr @ rr), 2), "rows", rr.size,
                      "control", round(float(rr[:nctrl] @ rr[:nctrl]), 2), flush=True)
                j = nctrl
                for c in CELLS[a.res]:
                    print("cell", c, "win block", np.round(rr[j:j + 4], 2), "prior", round(float(rr[j + 4]), 2), flush=True)
                    j += 5
            sig = np.sqrt(np.diag(o["cov_sol"] if os.environ.get("KF_COV", "sol") == "sol" else o["cov"]))
            pr = (o["par"][:12] - 0.0) / sig[:12]
            pulls.append(pr)
            rows.append({"toy": t, "chi2": o["chi2"], "ndf": o["ndf"], "iters": o["iters"],
                         "last_over_sigma": o["last_over_sigma"], "theta": o["par"][:12].tolist(),
                         "sigma": sig[:12].tolist(), "chi2_sol": o["chi2_sol"],
                         "sigma_start": np.sqrt(np.diag(o["cov"]))[:12].tolist(), "L": float(o["par"][12]),
                         "cells": {str(c): o["par"][13 + 4 * k:17 + 4 * k].tolist()
                                   for k, c in enumerate(CELLS[a.res])}})
            print("toy", t, "chi2/ndf", round(o["chi2"] / o["ndf"], 3), "iters", o["iters"],
                  "maxpull", round(float(np.max(np.abs(pr))), 2), flush=True)
        P = np.array(pulls)
        print("pull width", np.std(P, axis=0).round(3))
        print("pull mean ", np.mean(P, axis=0).round(3))
        print("median quoted sigma", np.median(np.array([r["sigma"] for r in rows]), axis=0).round(6))
        out = a.out or os.path.join(HERE, "kfit_toys_%s.json" % a.res)
        json.dump({"res": a.res, "toys": rows, "seed": a.seed, "sig_delta": a.sig_delta}, open(out, "w"), indent=1)
        print("wrote", out)


if __name__ == "__main__":
    main()
