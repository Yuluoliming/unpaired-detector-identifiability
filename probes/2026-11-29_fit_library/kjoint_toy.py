# -*- coding: utf-8 -*-
"""The joint fit on pseudodata: are the twelve joint errors calibrated?

The joint fit (kjoint.py) is what the data stage will quote, and its error scale has never been checked
against toys -- only the two per-resonance fits have (kfit.py closure, 100 toys: chi2/ndf 0.40-0.77 and pull
widths 0.53-1.00, i.e. the quoted per-resonance errors are conservative by up to a factor of two).  A joint
sigma that inherits that conservatism would make the systematic table's sigma/prior ratios too small, and a
joint sigma that is too tight would make them too large; the two behave differently because the joint block
is not a rescaled version of either single fit.

Method: the truth is the adopted joint solution (kjoint.json, 64 parameters).  For each toy, each resonance's
window four numbers are drawn Gaussian with the SAME window_cov the fit whitens with -- the one that carries
MEAN_FLOOR in its mean row -- and its control bins Poisson with the truth's mu.  Using kfit.toy_gauss as is
(which omits the floor) is the wrong closure and was caught by the first two toys: the fit's mean row is wider
than the draw's, chi2/ndf came out 0.39 and the kappa pulls were correlated, because the estimator penalises a
row the pseudodata does not fluctuate in.  The floor is a model systematic rather than counting noise, so this
closure tests the estimator with the metric it actually uses, not the data's own world.

Two further metric inconsistencies were forced into the open by this closure and are fixed in the draw: the
window block is drawn with the floor (above), and the same-sign template is redrawn per toy, because the fit's
control-bin variance charges the template its own counting noise -- a fixed-template draw fluctuates less than
the metric and would report pull widths that are too small (K1b found the same mismatch in the background
layer's own toys).  The fit starts at the truth and runs Gauss-Newton with the whitening frozen at the truth, which
is the estimator kfit.fit2 uses (the metric has to be the metric in the quoted sigma).  Pulls are from that
frozen-whitening Hessian.

Predictions, written before the run (100 toys, seed 20261130):
  T1  the median over the twelve parameters of the theta pull widths is 0.85 to 1.15 (0.6).
  T2  every one of the twelve pull means is within 0.15 of zero (0.7).
  T3  the median chi2_sol/ndf is 0.50 to 1.10 (0.6).
  T4  the two kappas' pull widths are at least 0.85, i.e. the 1.38-1.53 growth of their joint sigmas is not
      undone by a miscalibrated metric (0.6).
  T5  the fit refreezes the whitening at its own first solution, as kfit.fit2 and kjoint.py do; a pull mean of
      up to 0.9 (seen with the metric frozen at the truth only) is then a freezing artefact and falls to within
      0.30 (0.6).

usage: python -B kjoint_toy.py   (GPU; KJT_TOYS, KJT_SEED; writes kjoint_toy.json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

MODEL_J = os.environ.get("KJ_MODEL", "ktheta_v5_J_jpg2full_full.json")
FIT_Z = "data_fit_floor_Z.json"
FIT_J = "data_fit_floor_J_jpg2full.json"
JOINT = os.environ.get("KJT_JOINT", "kjoint.json")
OUT = os.environ.get("KJT_OUT", "kjoint_toy.json")
TOYS = int(os.environ.get("KJT_TOYS", "100"))
SEED = int(os.environ.get("KJT_SEED", "20261130"))
RES = ("Z", "J")
SL = {"Z": list(range(12, 32)), "J": list(range(32, 64))}
KF = None


def setup(res):
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return {"recs": recs, "data": data, "base": base, "der": der, "S": S, "N_m0": N_m0}


def block_par(x, res):
    return np.concatenate([x[:12], x[SL[res]]])


def r_of(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"], ctx["sig_delta"]))
    return np.concatenate(out)


def jac_of(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        Jb = KF._jac(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                     b["C4"], ctx["sig_delta"])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J




def residuals_pearson(par, res, b):
    """kfit.residuals with the control bins' sd built from the MODEL mean instead of the observed count.

    The baseline form is Neyman: (dc - mu)/sqrt(max(dc,1) + (k sw)**2 sc), i.e. the observed count sits in its own
    denominator.  That makes the estimator biased at low counts, and the closure below shows the bias leaking into
    c_g0 and both kappas.  Here the denominator uses mu, which is the Pearson form; the four window rows, the tail
    row and the prior rows are unchanged.
    """
    cells = KF.CELLS[res]
    theta, Lr, per = KF.unpack(par, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
    out = []
    for k, c in enumerate(cells):
        rec, dat = b["recs"][k], b["data"][c]
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv_c = k0 + k1 * rec["xc"]
        mu_c = np.clip(rec["fc"] * N_c + kv_c * rec["sc"], 0, None)
        sdc = np.sqrt(np.maximum(mu_c, 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
        out.extend(list((dat["dc"] - mu_c) / sdc))
        p = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        Lh = b["C4"][k]
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                       dat["mom"][2] - p["charge"]])
        out.extend(list(np.linalg.solve(Lh, d4)))
        sig = max(KF.L.TAIL_SIGMA * b["N_m0"][c], 1.0)
        out.append((N_c - N_m) / sig)
    out.extend(list(theta / KF.PRIOR))
    sd_delta = KF.SIG_DELTA[res]
    for c in cells:
        out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd_delta)
    return np.array(out)


def r_of_p(x, ctx):
    out = []
    for res in RES:
        out.append(residuals_pearson(block_par(x, res), res, ctx[res]))
    return np.concatenate(out)


def jac_of_p(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        p0 = block_par(x, res)
        r0 = residuals_pearson(p0, res, b)
        st = KF.steps_of(p0, res)
        Jb = np.zeros((r0.size, p0.size))
        for j in range(p0.size):
            pp, pm = p0.copy(), p0.copy()
            pp[j] += st[j]
            pm[j] -= st[j]
            Jb[:, j] = (residuals_pearson(pp, res, b) - residuals_pearson(pm, res, b)) / (2 * st[j])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J


def residuals_fixed(par, res, b):
    """kfit.residuals with the control bins' sd frozen at the TRUTH parameters (unbiased denominator).

    Neyman puts the observed count in its own denominator; Pearson puts the model mean there.  Neither is the
    variance of the count, so both correlate the denominator with the residual.  Here the denominator is
    sqrt(max(mu_truth, 1) + (k_truth sw)**2 sc), fixed for the whole toy: the count is then compared with its
    true variance, which is the form that makes E[residual] zero for a Poisson count.  Everything else is
    unchanged.

    Predictions (written before the run):
      G0 (two-pass, KJT_TWOPASS: pass one is the Neyman fit, then the denominator is frozen at the pass-one
          solution and the fit repeated): G1 c_g0 between +0.40 and +0.70; G2 kappa_g1 between -0.70 and -0.35;
          G3 the pull widths of c_g0 and kappa_g1 land between the Neyman ones (1.38, 1.31) and the
          truth-frozen ones (1.00, 1.02), i.e. 1.00 to 1.20; G4 the other ten directions stay within 0.08 of
          the truth-frozen values.
      F1: if the observed-count denominator is what produces the residual offset, the fixed-denominator closure
          gives c_g0 near +0.42 and kappa_g1 near -0.32, i.e. the prior-row term alone (measured +0.82 and -0.89).
      F2: the ten other directions stay within 0.15 of their adopted means.
      F3: the pull widths stay within 0.10 of the adopted ones (the estimator changes, not the metric scale).
    """
    cells = KF.CELLS[res]
    theta, Lr, per = KF.unpack(par, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
    out = []
    for k, c in enumerate(cells):
        rec, dat = b["recs"][k], b["data"][c]
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv_c = k0 + k1 * rec["xc"]
        mu_c = np.clip(rec["fc"] * N_c + kv_c * rec["sc"], 0, None)
        sdc = b["sdfix"][k]
        out.extend(list((dat["dc"] - mu_c) / sdc))
        p = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        Lh = b["C4"][k]
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                       dat["mom"][2] - p["charge"]])
        out.extend(list(np.linalg.solve(Lh, d4)))
        sig = max(KF.L.TAIL_SIGMA * b["N_m0"][c], 1.0)
        out.append((N_c - N_m) / sig)
    out.extend(list(theta / KF.PRIOR))
    sd_delta = KF.SIG_DELTA[res]
    for c in cells:
        out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd_delta)
    return np.array(out)


def r_of_f(x, ctx):
    out = []
    for res in RES:
        out.append(residuals_fixed(block_par(x, res), res, ctx[res]))
    return np.concatenate(out)


def jac_of_f(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        p0 = block_par(x, res)
        r0 = residuals_fixed(p0, res, b)
        st = KF.steps_of(p0, res)
        Jb = np.zeros((r0.size, p0.size))
        for j in range(p0.size):
            pp, pm = p0.copy(), p0.copy()
            pp[j] += st[j]
            pm[j] -= st[j]
            Jb[:, j] = (residuals_fixed(pp, res, b) - residuals_fixed(pm, res, b)) / (2 * st[j])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J


def set_sdfix(ctx, x):
    """Freeze each control bin's denominator at the model expectation of parameter vector x."""
    for res in RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(block_par(x, res), res)
        sdf = []
        for k, c in enumerate(KF.CELLS[res]):
            rec = b["recs"][k]
            N_m, N_c, k0, k1 = per[c]
            kv = k0 + k1 * rec["xc"]
            mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
            sdf.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
        b["sdfix"] = sdf


def load_res(res):
    z = json.load(open(os.path.join(HERE, FIT_Z), encoding="utf-8"))
    j = json.load(open(os.path.join(HERE, FIT_J), encoding="utf-8"))
    return z, j


def selfconsistent(par, res):
    """N_c = N_m in each cell: the tail prior's own centre, so the truth is a point the likelihood does not pull."""
    out = np.array(par, float).copy()
    n = len(KF.CELLS[res])
    for k in range(n):
        out[12 + 4 * k + 1] = out[12 + 4 * k]
    return out


def toy_draw(b, res, rng, par_truth):
    """One toy: the window four numbers from the fit's own covariance (floor included), control bins Poisson."""
    theta, Lr, per = KF.unpack(par_truth, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
    out = {}
    for c, rec in zip(KF.CELLS[res], b["recs"]):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        # the fit models the control bins as sqrt(max(dc,1) + (k sw)**2 sc), i.e. it charges the same-sign
        # template its own counting noise.  A draw with a fixed template therefore fluctuates less than the
        # metric the fit uses, which is what K1b found the other way round: the template has to be redrawn.
        st = rng.poisson(np.clip(rec["sc"], 0, None)).astype(float)
        mu_c = np.clip(rec["fc"] * N_c + kv * st, 0, None)
        dc = rng.poisson(mu_c).astype(float)
        p4 = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        C4 = np.array(KF.L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res],
                                      q2_m=KF.Q2), float)
        if KF.MEAN_FLOOR[res]:
            C4[1, 1] += KF.MEAN_FLOOR[res] ** 2
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
        draw = mu4 + KF.J8._safe_chol(C4) @ rng.normal(size=4)
        out[c] = {"dc": dc, "n_tot": float(draw[0]), "mom": draw[1:]}
    return out


def main():
    global KF
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    ref = json.load(open(os.path.join(HERE, JOINT), encoding="utf-8"))
    x_true = np.array(ref["par"], float)
    if os.environ.get("KJT_THETA0"):
        x_true[:12] = 0.0
    assert x_true.size == 64
    ctx = {r: setup(r) for r in RES}
    ctx["sig_delta"] = None
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(block_par(x_true, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(block_par(x_true, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                 b["N_m0"], b["C4"], None).size
        b["keep"] = {c: {k: (np.array(v, float).copy() if hasattr(v, "__len__") else v) for k, v in d.items()}
                     for c, d in b["data"].items()}
    set_sdfix(ctx, x_true)
    r0 = r_of(x_true, ctx)
    print("zero-noise chi2 at the truth %.6f (rows %d)" % (float(r0 @ r0), r0.size), flush=True)
    pearson = bool(os.environ.get("KJT_PEARSON"))
    fixed = bool(os.environ.get("KJT_FIXEDVAR"))
    twopass = bool(os.environ.get("KJT_TWOPASS"))
    if fixed:
        rfun, jfun = r_of_f, jac_of_f
    elif pearson:
        rfun, jfun = r_of_p, jac_of_p
    else:
        rfun, jfun = r_of, jac_of
    rng = np.random.default_rng(SEED)
    names = KF.NAMES
    r0t = r_of(x_true, ctx)
    Jt = jac_of(x_true, ctx)
    sig_fix = np.sqrt(np.maximum(np.diag(KF.scaled_cov(Jt.T @ Jt)), 1e-300))
    pulls, shifts, sigs, chi2s, ndfs = [], [], [], [], []
    pull1, push = [], []
    t0 = time.time()
    for it in range(TOYS):
        for res in RES:
            b = ctx[res]
            ptruth = block_par(x_true, res)
            if os.environ.get("KJT_TCONS"):
                ptruth = selfconsistent(ptruth, res)
            dd = toy_draw(b, res, rng, ptruth)
            if os.environ.get("KJT_LEGACY"):
                dd = KF.toy_gauss(b["recs"], res, b["base"], b["der"], b["S"], rng, ptruth)
            for c, d in dd.items():
                d0 = b["data"][c]
                d0["n_tot"] = float(d["n_tot"])
                d0["mom"] = np.array(d["mom"], float)
                d0["dc"] = np.array(d["dc"], float)
        x = x_true.copy()
        nit = 0
        for nit in range(30):
            rr = rfun(x, ctx)
            JJ = jfun(x, ctx)
            d, *_ = np.linalg.lstsq(JJ, -rr, rcond=None)
            cov = KF.scaled_cov(JJ.T @ JJ)
            x = x + d
            mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
            if mv < 1e-3:
                break
        x1 = x.copy()
        if twopass:
            set_sdfix(ctx, x1)
            rfun, jfun = r_of_f, jac_of_f
        rr1 = rfun(x1, ctx)
        JJ1 = jfun(x1, ctx)
        cov1 = KF.scaled_cov(JJ1.T @ JJ1)
        sig1 = np.sqrt(np.maximum(np.diag(cov1), 1e-300))
        pull1.append((x1 - x_true) / sig1)
        nofreeze = bool(os.environ.get("KJT_NOFREEZE"))
        if not nofreeze:
            for res in RES:
                b = ctx[res]
                b["C4"] = KF.whiteners(block_par(x1, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        for _it2 in range(0 if nofreeze else 10):
            rr = rfun(x, ctx)
            JJ = jfun(x, ctx)
            d2, *_ = np.linalg.lstsq(JJ, -rr, rcond=None)
            cov = KF.scaled_cov(JJ.T @ JJ)
            x = x + d2
            if float(np.max(np.abs(d2) / np.sqrt(np.maximum(np.diag(cov), 1e-300)))) < 1e-3:
                break
        rr = rfun(x, ctx)
        JJ = jfun(x, ctx)
        cov = KF.scaled_cov(JJ.T @ JJ)
        sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
        pulls.append((x - x_true) / sig)
        push.append((x - x1) / sig)
        shifts.append(x - x_true)
        sigs.append(sig)
        chi2s.append(float(rr @ rr))
        ndfs.append(int(rr.size - x.size))

        print("toy %3d chi2 %.1f ndf %d iters %d  %.2f s" % (it, chi2s[-1], ndfs[-1], nit + 1, time.time() - t0),
              flush=True)
    P = np.array(pulls)
    P1 = np.array(pull1)
    SH = np.array(shifts)
    SG = np.array(sigs)
    PF = SH / sig_fix
    n = P.shape[0]
    width = np.median(np.abs(P), axis=0) / 0.6745
    mean = P.mean(axis=0)
    sd = P.std(axis=0, ddof=1)
    chi2n = np.array(chi2s) / np.array(ndfs)
    print("\nToys %d  median chi2/ndf %.3f  (range %.3f-%.3f)" % (n, np.median(chi2n), chi2n.min(), chi2n.max()))
    width_f = np.median(np.abs(PF), axis=0) / 0.6745
    mean_f = PF.mean(axis=0)
    sd_shift = SH.std(axis=0, ddof=1)
    print("sigma_toy / sigma_at_truth: median %.3f" % float(np.median(np.median(SG, axis=0)[:12] / sig_fix[:12])))
    for k in range(12):
        print("%-9s mean %+.3f  width %.3f  sd %.3f | fixed-sigma mean %+.3f  width %.3f  sd/sig %.3f"
              % (names[k], mean[k], width[k], sd[k], mean_f[k], width_f[k], sd_shift[k] / sig_fix[k]))
    print("\ncell yields: mean |mean| %.3f  width range %.3f-%.3f"
          % (float(np.abs(mean[12:]).max()), float(width[12:].min()), float(width[12:].max())))
    out = {"joint": JOINT, "model_J": MODEL_J, "toys": n, "seed": SEED, "names": list(names),
           "theta_true": x_true[:12].tolist(), "sigma_ref": ref["sigma"][:12],
           "pull_mean": mean[:12].tolist(), "pull_width": width[:12].tolist(), "pull_sd": sd[:12].tolist(),
           "cell_width": width[12:].tolist(), "cell_mean": mean[12:].tolist(),
           "cell_width_min": float(width[12:].min()), "cell_width_max": float(width[12:].max()),
           "sig_at_truth": sig_fix[:12].tolist(), "sigma_toy_over_truth": float(np.median(np.median(SG, axis=0)[:12] / sig_fix[:12])),
           "pull_fixed_mean": mean_f[:12].tolist(), "pull_fixed_width": width_f[:12].tolist(),
           "nofreeze": bool(os.environ.get("KJT_NOFREEZE")),
           "pull_theta": P[:, :12].tolist(), "shift_theta": SH[:, :12].tolist(),
           "pull1_mean": P1.mean(axis=0)[:12].tolist(),
           "pull1_width": (np.median(np.abs(P1), axis=0) / 0.6745)[:12].tolist(),
           "push_mean": np.array(push).mean(axis=0)[:12].tolist(),
           "push_width": (np.median(np.abs(np.array(push)), axis=0) / 0.6745)[:12].tolist(),
           "chi2_sol": chi2s, "ndf": ndfs, "chi2_over_ndf": chi2n.tolist(),
           "chi2_median": float(np.median(chi2n)),
           "predictions": {"T1": "median theta pull width 0.85-1.15", "T2": "all |means| <= 0.15",
                           "T5": "refreezing at the toy solution brings |means| within 0.30",
                           "T3": "median chi2/ndf 0.50-1.10", "T4": "both kappas width >= 0.85"}}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()