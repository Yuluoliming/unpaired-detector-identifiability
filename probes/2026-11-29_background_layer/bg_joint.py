# -*- coding: utf-8 -*-
"""K8: the joint fit in mode B (k0, k1 and the model's tail as parameters of the same likelihood that measures
the physics), against toys of the data drawn from the truth - and the same toys read in mode A, for the contrast.

Known answers, written 2026-11-29 02:20 PST, before this file's first run:

  K8a  Mode B, 200 toys, both groups: the pull widths of the four physics parameters (a_Z, s_Z, a_J, s_J) come
       out between 0.90 and 1.10; their means between -0.30 and +0.30.
  K8b  Mode B's chi2 / ndf of the whole fit, pooled over the 200 toys, between 0.95 and 1.05.
  K8c  Mode A (k frozen at this layer's estimate, its covariance folded into the three numbers' systematic):
       the ratio of the toys' empirical standard deviation of a and s to the fit's own sigma is reported, no
       line - the mode's known defect is that the window's total is used twice, so a ratio below one is expected.
  K8d  Both modes recover the injected (a, s) the same way: the difference between the two modes' means of a and
       s is below 0.15 of the mode B sigma.

What is generated per toy (entry level, so nothing in the fit is assumed):
  * the same-sign template is redrawn (Poisson) from the layer's own per-bin counts, independently of the data;
  * the background's window entries follow that template with the truth's (k0, k1), uniform inside each bin;
  * the signal's entries are Gaussian in mass with the truth's shift a and width scale s, and Gaussian in charge;
  * the data's control counts are Poisson around f_c N_c + (k0 + k1 x_c) s_c with the truth's N_c = t N_m;
  * the fit sees only the arrays (bg_fitlayer_arrays.npz), the layer's fit values and these toys.

K9, written 2026-11-29 03:32 PST, before its first run: with the whitening frozen at each toy's best-fit point,
the marginal error of s reproduces the toys' scatter -- median sigma_s(frozen) / sd(s) between 0.85 and 1.15,
and the same for a -- in both resonances, mode B. It is reported, not judged, in mode A.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bg_fitlayer as F
import bg_like as L

MRES = {"Z": 91.1876, "J": 3.0969}
CELLS = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
WIDTH = {"Z": 1.0, "J": 0.01}
HALF = {"Z": 30.0, "J": 0.475}          # the layer's x is normalised by the half range; the masses are m_res + x * HALF
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "sd2")
MM = {"Z": 91.1876, "J": 3.0969}            # the model's window mean mass, no shift
VM = {"Z": 2.56, "J": 9.0e-4}               # 1.6 GeV and 30 MeV
Q2 = 0.01                                   # the entries' charge variance (sd 0.1)
QM = 0.0
A_TRUE = {"Z": 0.002, "J": 0.0005}           # injected mass shifts, GeV
S_TRUE = {"Z": 1.02, "J": 1.05}              # injected width scales
SEED = 20261130
T = 200
ITER = 8
OUT = os.path.join(HERE, os.environ.get("K8_OUT", "bg_joint_K8.json"))


def load():
    a = np.load(F.OUTN)
    d = json.load(open(F.OUTJ))
    recs = {}
    for res, cells in CELLS.items():
        recs[res] = []
        for cell in cells:
            rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
            rec["ck"] = a["%s_%d_cov_k_cond" % (res, cell)]
            rec["cell"] = cell
            ff = d[res][str(cell)]["fit"]
            rec["fit"] = ff
            recs[res].append(rec)
    return recs


def moments3(v, w=None):
    """(mean, unbiased variance, mean charge) of a weighted sample."""
    if w is None:
        w = np.ones_like(v["m"])
    s0 = float(w.sum())
    mu = float(w @ v["m"]) / s0
    m2 = float(w @ (v["m"] ** 2)) / s0
    var = (m2 - mu * mu) * s0 / max(s0 - 1.0, 1.0)
    chg = float(w @ v["q"]) / s0
    return np.array([mu, var, chg])


def _safe_chol(C):
    """Cholesky with a *per-row* jitter: the four numbers' variances span 15 orders of magnitude
    (the window's total ~1e6, its variance's variance ~1e-10), so a jitter sized by the trace would
    swamp the small rows and inflate their quoted errors by a factor of 1e2. Sizing it by each row's
    own variance keeps it a rounding guard."""
    d = np.diag(C).copy()
    C = C + np.diag(np.where(d > 0.0, d, 1.0) * 1e-12)
    return np.linalg.cholesky(C)


def gen(rec, res, rng, N_m, N_c, k0, k1, a, s):
    """One toy: entry-level data from the truth (a, s) and the truth's (N_m, N_c, k0, k1)."""
    xc, sc, fc, xw, sw, fw = rec["xc"], rec["sc"], rec["fc"], rec["xw"], rec["sw"], rec["fw"]
    m_res = MRES[res]
    kv_c = k0 + k1 * xc
    kv_w = k0 + k1 * xw
    Sc = rng.poisson(np.clip(sc, 0, None)).astype(float)
    Sw = rng.poisson(np.clip(sw, 0, None)).astype(float)
    dc = rng.poisson(np.clip(fc * N_c + kv_c * Sc, 0, None)).astype(float)
    n_w = rng.poisson(np.clip(kv_w * Sw, 0, None))
    m_w, q_w = [], []
    for i in range(xw.size):
        if n_w[i] == 0:
            continue
        m_w.append(xw[i] * HALF[res] + m_res + (rng.random(n_w[i]) - 0.5) * WIDTH[res])
        q_w.append(rec["q_b"][i] + np.sqrt(rec["sd2"]) * rng.normal(size=n_w[i]))
    m_w = np.concatenate(m_w) if m_w else np.zeros(0)
    q_w = np.concatenate(q_w) if q_w else np.zeros(0)
    n_s = rng.poisson(max(float(fw.sum()) * N_m, 0.0))
    m_s = (MM[res] + a) + np.sqrt(VM[res]) * s * rng.normal(size=n_s)
    q_s = QM + np.sqrt(Q2) * rng.normal(size=n_s)
    v = {"m": np.concatenate([m_s, m_w]), "q": np.concatenate([q_s, q_w])}
    return {"dc": dc, "n_tot": float(v["m"].size), "mom": moments3(v), "m4e": None}


def whiteners(par, recs, res, data, mode, N_m0):
    """The Cholesky factor of each cell's three-number covariance, at this value of the parameters.

    The factors are computed once per Gauss-Newton iteration and then held fixed while the numerical
    derivatives are taken: the covariance is a measured property of the background (it comes from the layer,
    through k0, k1 and the template), not a function of the signal's mass shift and resolution scale, and
    differentiating through it as well puts a spurious term of order d(ln C)/d(theta) into the Jacobian. In
    Z that term is large -- the variance row is dominated by the template count term -- and it pinned s.
    """
    a, s = par[0], par[1]
    out = []
    i = 2
    for k_cell, (rec, dat) in enumerate(zip(recs, data)):
        if mode == "B":
            N_m, N_c, k0, k1 = par[i:i + 4]
            i += 4
        else:
            N_m, N_c = par[i:i + 2]
            k0, k1 = rec["fit"]["k0"], rec["fit"]["k1"]
            i += 2
        m_m, v_m = MM[res] + a, VM[res] * s ** 2
        N_mw = float(rec["fw"].sum()) * N_m
        if mode == "B":
            # the window's total and its three moments are whitened together: the template's count noise is
            # common to them, and dropping the correlation over-states sigma_s by 1.9 in Z (K8).
            C4 = L.window_cov(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res], q2_m=Q2)
            out.append(_safe_chol(C4))
            continue
        p = L.predict(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res])
        m4e, q2 = L.mixture_moments(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res], q2_m=Q2)
        C = L.poisson_cov(p, m4e, q2)
        C = C + L.syst_cov(rec, N_mw, m_m, v_m, QM, k0, k1, rec["ck"], m_res=MRES[res])
        out.append(_safe_chol(C[1:, 1:]))
    return out


def residuals(par, recs, res, data, mode, N_m0, Cfix=None):
    """N_m0 is the layer's own N_m per cell: the tail prior's width is 20 percent of it."""
    """Cfix, when given, holds the three-number Cholesky factors fixed (see whiteners())."""
    """Whitened residuals of one group; par = (a, s) then per cell (N_m, N_c, k0, k1) [mode B] or (N_m, N_c)."""
    a, s = par[0], par[1]
    out = []
    i = 2
    for k_cell, (rec, dat) in enumerate(zip(recs, data)):
        cell = rec["cell"]
        if mode == "B":
            N_m, N_c, k0, k1 = par[i:i + 4]
            i += 4
        else:
            N_m, N_c = par[i:i + 2]
            k0, k1 = rec["fit"]["k0"], rec["fit"]["k1"]
            i += 2
        m_m, v_m = MM[res] + a, VM[res] * s ** 2
        # predict() takes the window's signal count; N_m is the full range's (rows use fw.sum() * N_m)
        N_mw = float(rec["fw"].sum()) * N_m
        p = L.predict(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res])
        # the layer's rows
        kv_c = k0 + k1 * rec["xc"]
        sd_c = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
        r = list((dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sd_c)
        pred_w = float(rec["fw"].sum()) * N_m + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        sig = max(L.TAIL_SIGMA * N_m0[k_cell], 1.0)
        if mode == "B":
            # the window's total and its three moments: one block, whitened together (see whiteners)
            if Cfix is None:
                C4 = L.window_cov(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res], q2_m=Q2)
                Lh = _safe_chol(C4)
            else:
                Lh = Cfix[k_cell]
            d4 = np.array([dat["n_tot"] - pred_w,
                           dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
            r.extend(np.linalg.solve(Lh, d4))
            r.append((N_c - N_m) / sig)
        else:
            sdt = np.sqrt(max(dat["n_tot"], 1.0) + float(np.maximum(k0 + k1 * rec["xw"], 0.0) ** 2 @ rec["sw"]))
            r.append((dat["n_tot"] - pred_w) / sdt)
            r.append((N_c - N_m) / sig)
            d3 = dat["mom"] - np.array([p["mean"], p["var"], p["charge"]])
            if Cfix is None:
                m4e, q2 = L.mixture_moments(rec, N_mw, m_m, v_m, QM, k0, k1, m_res=MRES[res], q2_m=Q2)
                C = L.poisson_cov(p, m4e, q2)
                C = C + L.syst_cov(rec, N_mw, m_m, v_m, QM, k0, k1, rec["ck"], m_res=MRES[res])
                Lh = _safe_chol(C[1:, 1:])
            else:
                Lh = Cfix[k_cell]
            r.extend(np.linalg.solve(Lh, d3))
        out.extend(r)
    return np.array(out)


def fit_joint(par, recs, res, data, mode, N_m0, steps):
    par = np.array(par, dtype=float)
    Cfix = None
    for _ in range(ITER):
        Cfix = whiteners(par, recs, res, data, mode, N_m0)
        r0 = residuals(par, recs, res, data, mode, N_m0, Cfix)
        J = np.zeros((r0.size, par.size))
        for j in range(par.size):
            h = steps[j]
            pp = par.copy()
            pp[j] = par[j] + h
            pm = par.copy()
            pm[j] = par[j] - h
            J[:, j] = (residuals(pp, recs, res, data, mode, N_m0, Cfix)
                       - residuals(pm, recs, res, data, mode, N_m0, Cfix)) / (2.0 * h)
        A = J.T @ J
        b = J.T @ r0
        d = np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, -b)
        par = par + d
        if np.max(np.abs(d) / np.maximum(np.abs(par), 1e-9)) < 1e-10:
            break
    Cfix = whiteners(par, recs, res, data, mode, N_m0)
    r0 = residuals(par, recs, res, data, mode, N_m0, Cfix)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        h = steps[j]
        pp = par.copy()
        pp[j] = par[j] + h
        pm = par.copy()
        pm[j] = par[j] - h
        J[:, j] = (residuals(pp, recs, res, data, mode, N_m0, Cfix)
                   - residuals(pm, recs, res, data, mode, N_m0, Cfix)) / (2.0 * h)
    Cov = np.linalg.pinv(J.T @ J)
    return par, Cov, float(r0 @ r0), r0.size - par.size


def cov_at_fixed_whitening(par, recs, res, data, mode, N_m0, steps):
    """The marginal covariance of (a, s) when the covariance matrix is frozen at par and not differentiated.

    K8e showed that the quasi-likelihood Hessian overstates Z's scatter in s by 1.94: the whitening -- the
    window's covariance -- is itself a function of (a, s) through k0, k1 and the template, and the second
    derivative through it is a term with no counterpart in the scatter of the fitted values. Freezing the
    whitening at the fit's own point removes that term; the question K9 asks is whether what remains is the
    error the data-stage fit should quote.
    """
    Cfix = whiteners(par, recs, res, data, mode, N_m0)
    r0 = residuals(par, recs, res, data, mode, N_m0, Cfix)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        h = steps[j]
        pp = par.copy()
        pp[j] = par[j] + h
        pm = par.copy()
        pm[j] = par[j] - h
        J[:, j] = (residuals(pp, recs, res, data, mode, N_m0, Cfix)
                   - residuals(pm, recs, res, data, mode, N_m0, Cfix)) / (2.0 * h)
    A = J.T @ J
    return np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, np.eye(par.size))


def main():
    global T
    T = int(os.environ.get("K8_T", str(T)))
    rng = np.random.default_rng(SEED)
    recs = load()
    out = {"seed": SEED, "T": T, "injected": {"a": A_TRUE, "s": S_TRUE},
           "known_answers_written_2026_11_29_02_20": {
               "K8a": "mode B pull widths of a and s in 0.90 to 1.10, means in -0.30 to 0.30",
               "K8b": "mode B chi2 / ndf pooled 0.95 to 1.05",
               "K8c": "mode A empirical sd over sigma reported, no line",
               "K8d": "the two modes' means of a and s differ by under 0.15 of the mode B sigma"},
           "known_answers_written_2026_11_29_03_12": {
               "why": "K8's first run failed K8a for Z's s (pull width 0.517). The cause was the moment block: the window's three moments carried the template's count noise while the window's total row, which carries the same noise, was whitened separately, so the correlation between them was dropped. window_cov whitens the total and the three moments together. The lines below are the same as K8a and K8b, written before this run; the first run stands as recorded.",
               "K8e": "with the joint window block, mode B's pull widths of a and s are 0.90 to 1.10 and the pooled chi2/ndf is 0.95 to 1.05, in both resonances"},
           "known_answers_written_2026_11_29_03_32": {
               "why": "the quasi-likelihood Hessian overstates Z's scatter in s by 1.94 because the whitening is differentiable in (a, s); freezing it at the fit's own point drops that term. The question is whether the frozen Hessian, which the data-stage fit can compute in one pass, reproduces the scatter.",
               "K9": "mode B, both resonances: median sigma_s(frozen) / sd(s) and median sigma_a(frozen) / sd(a) in 0.85 to 1.15"}}
    res_all = {}
    for res in ("Z", "J"):
        rs = recs[res]
        truth = []
        for r in rs:
            ff = r["fit"]
            truth.append({"N_m": ff["N_m"], "N_c": ff["N_c"], "k0": ff["k0"], "k1": ff["k1"]})
        N_m0 = [r["fit"]["N_m"] for r in rs]
        res_all[res] = {"B": {"a": [], "s": [], "chi2": [], "ndf": 0},
                        "A": {"a": [], "s": [], "chi2": [], "ndf": 0}}
        for _ in range(T):
            data = [gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], A_TRUE[res], S_TRUE[res])
                    for r, t in zip(rs, truth)]
            for mode in ("B", "A"):
                par0 = [0.0, 1.0]
                steps = [1e-5, 1e-5]
                for r, t in zip(rs, truth):
                    if mode == "B":
                        par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
                        steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
                    else:
                        par0 += [t["N_m"], t["N_c"]]
                        steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3)]
                par, Cov, chi2, ndf = fit_joint(par0, rs, res, data, mode, N_m0, np.array(steps))
                # the numeric Jacobian's step for a and s must be small against their own error: J/psi's
                # sigma_a is about 2e-5 GeV, so the pilot's 1e-5 step resolves nothing and the pull width
                # came out 1.7 (smoke run at T=20). Second pass with steps of a thousandth of the pilot's sd.
                st2 = np.array(steps)
                st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
                par, Cov, chi2, ndf = fit_joint(par, rs, res, data, mode, N_m0, st2)
                res_all[res][mode]["a"].append(float(par[0]))
                res_all[res][mode]["s"].append(float(par[1]))
                res_all[res][mode]["chi2"].append(chi2)
                res_all[res][mode]["ndf"] = ndf
                res_all[res][mode].setdefault("sig_a", []).append(float(np.sqrt(max(Cov[0, 0], 0.0))))
                res_all[res][mode].setdefault("sig_s", []).append(float(np.sqrt(max(Cov[1, 1], 0.0))))
                if mode == "B":
                    CovF = cov_at_fixed_whitening(par, rs, res, data, mode, N_m0, st2)
                    res_all[res][mode].setdefault("sig_a_fix", []).append(float(np.sqrt(max(CovF[0, 0], 0.0))))
                    res_all[res][mode].setdefault("sig_s_fix", []).append(float(np.sqrt(max(CovF[1, 1], 0.0))))
        rep = {}
        for mode in ("B", "A"):
            d = res_all[res][mode]
            A_ = np.array(d["a"])
            S_ = np.array(d["s"])
            sa = np.array(d["sig_a"]) if "sig_a" in d else np.array(d["B"]["sig_a"])
            ss = np.array(d["sig_s"])
            rep[mode] = {"mean_a": float(A_.mean()), "sd_a": float(A_.std(ddof=1)),
                         "mean_s": float(S_.mean()), "sd_s": float(S_.std(ddof=1)),
                         "sig_a": float(np.median(sa)), "sig_s": float(np.median(ss)),
                         "pull_a_mean": float(((A_ - A_TRUE[res]) / sa).mean()),
                         "pull_a_width": float(((A_ - A_TRUE[res]) / sa).std(ddof=1)),
                         "pull_s_mean": float(((S_ - S_TRUE[res]) / ss).mean()),
                         "pull_s_width": float(((S_ - S_TRUE[res]) / ss).std(ddof=1)),
                         "chi2_over_ndf": float(np.sum(d["chi2"]) / (d["ndf"] * T)),
                         "ratio_sd_over_sig_a": float(A_.std(ddof=1) / np.median(sa)),
                         "ratio_sd_over_sig_s": float(S_.std(ddof=1) / np.median(ss))}
            if "sig_s_fix" in d:
                saf = np.array(d["sig_a_fix"])
                ssf = np.array(d["sig_s_fix"])
                rep[mode]["sig_a_fix"] = float(np.median(saf))
                rep[mode]["sig_s_fix"] = float(np.median(ssf))
                rep[mode]["ratio_sd_over_sig_a_fix"] = float(A_.std(ddof=1) / np.median(saf))
                rep[mode]["ratio_sd_over_sig_s_fix"] = float(S_.std(ddof=1) / np.median(ssf))
        out[res] = rep
        out[res + "_raw"] = res_all[res]
        print("== %s" % res)
        for mode in ("B", "A"):
            v = rep[mode]
            print("  %s a: mean %+.3e pull mean %+.2f width %.3f | s: mean %.4f pull mean %+.2f width %.3f | chi2/ndf %.3f"
                  % (mode, v["mean_a"], v["pull_a_mean"], v["pull_a_width"], v["mean_s"], v["pull_s_mean"],
                     v["pull_s_width"], v["chi2_over_ndf"]))
            print("  %s sd/sigma: a %.3f  s %.3f" % (mode, v["ratio_sd_over_sig_a"], v["ratio_sd_over_sig_s"]))
            if "ratio_sd_over_sig_s_fix" in v:
                print("  %s sd/sigma at frozen whitening: a %.3f  s %.3f"
                      % (mode, v["ratio_sd_over_sig_a_fix"], v["ratio_sd_over_sig_s_fix"]))
    json.dump(out, open(OUT, "w"), indent=1)
    print("written", os.path.basename(OUT))



def diagnose():
    """At the truth: how big is each block of residuals, in units of its own sigma."""
    rng = np.random.default_rng(SEED)
    recs = load()
    for res in ("Z", "J"):
        rs = recs[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        data = [gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], A_TRUE[res], S_TRUE[res]) for r, t in zip(rs, truth)]
        par = [A_TRUE[res], S_TRUE[res]]
        for t in truth:
            par += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
        r0 = residuals(np.array(par, float), rs, res, data, "B", N_m0)
        i = 0
        print("== %s  total rms %.2f  n %d" % (res, float(np.sqrt(np.mean(r0 ** 2))), r0.size))
        blocks = []
        for rec, dat in zip(rs, data):
            nc = rec["xc"].size
            blocks.append(((rec["cell"], "ctrl"), r0[i:i + nc])); i += nc
            blocks.append(((rec["cell"], "win"), r0[i:i + 1])); i += 1
            blocks.append(((rec["cell"], "prior"), r0[i:i + 1])); i += 1
            blocks.append(((rec["cell"], "mom"), r0[i:i + 3])); i += 3
        for (cell, name), v in blocks:
            if name in ("win", "prior") or (name == "mom"):
                print("  %3s %-5s %s" % (cell, name, np.array2string(v, precision=2)))
            else:
                print("  %3s %-5s rms %.2f max %.2f" % (cell, name, float(np.sqrt(np.mean(v ** 2))), float(np.max(np.abs(v)))))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "diag":
        diagnose()
    else:
        main()
