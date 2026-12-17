# -*- coding: utf-8 -*-
"""Where the injection pulls hang: the toy noise does not match the fit's noise model.

Measured on the data: the control bins are consistent with a variance
    sigma_i^2 = mu_i + k^2 S_i        (Neyman two-pass chi2 616 on 572 rows, 1.08/row)
but not with Poisson alone (deviance 2411 on 508 rows, 4.7/row).  The toy generator draws
Poisson control bins (kfit.py:346) while the fit divides by sqrt(mu + k^2 S) (kfit.py:154);
the window mean carries the floor in the fit (kfit.py:186) but not in the toy (kfit.py:348).
Both mismatches make the toys fluctuate less than the fit expects, which shrinks the pulls.
SBC (arXiv:1804.06788) requires generation = inference.  arXiv:1903.07185 says a Neyman
chi-square biases the parameters; the pass-two freeze only reduces it.

Worlds in this script:
  --toy poisson|gauss   control-bin draws: Poisson(mu) as in kinject, or the Gaussian with the
                        fit's own variance mu + k^2 S (aligned).
  --floor on|off        window-mean draw with or without the floor variance the fit carries.
  --oracle-sd           fit the control rows with the standard deviations of the truth
                        (generation == inference exactly; a sanity world, not available on data).
  --world ney|dev       estimator: the two-pass Neyman chi-square, or the Poisson-deviance rows.

PREDICTIONS, written 2026-11-30 before this run (40 toys per world, seeds 992000+i):
  P5  toy gauss + ney + floor on: widths 0.85-1.15 for the ten non-eps parameters and |mean| <= 0.20;
      eps_g0 / eps_g1 may stay below 0.6.
  P6  oracle-sd on top of P5: widths 0.90-1.10, |mean| <= 0.10 for all twelve (the estimator itself
      is calibrated once generation = inference).
  P7  toy poisson + floor on (the old generator, floor only fixed): widths move up but means keep the
      kfloorpull pattern, i.e. the floor is not the whole story.
  P8  if P5/P6 hold, the 2200-test is rerun with the aligned generator and the two-pass estimator;
      the deviance rows are then a separate question for the data fit, not for the calibration.

usage:
    python -B kpois.py --world ney --toy gauss --floor on --toys 40 --seed 992000 --out kpois_g_on.json
    python -B kpois.py --world ney --toy gauss --floor off --toys 40 ...
    python -B kpois.py --world ney --toy gauss --floor on --oracle-sd --toys 40 ...
    python -B kpois.py --world ney --toy poisson --floor on --toys 40 ...
    python -B kpois.py --data            # deviance rows on the data (fit-quality diagnostic)
"""
import argparse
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

os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
import kfit as KF
import kbase as KB

RES = ("Z", "J")
FLOOR = dict(KF.MEAN_FLOOR_MEASURED)


def dev_resid(n, mu):
    n = np.asarray(n, float)
    mu = np.maximum(np.asarray(mu, float), 1e-300)
    nz = n > 0
    d = np.where(nz, 2.0 * (mu - n + n * np.log(np.where(nz, n / mu, 1.0))), 2.0 * mu)
    return np.sign(n - mu) * np.sqrt(np.maximum(d, 0.0))


def residuals_dev(par, res, recs, data, base, der, S, N_m0, C4=None):
    cells = KF.CELLS[res]
    sd = KF.SIG_DELTA[res]
    theta, Lr, per = KF.unpack(par, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = []
    for k, c in enumerate(cells):
        rec, dat = recs[k], data[c]
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        mu = rec["fc"] * N_c + kv * rec["sc"]
        out.extend(list(dev_resid(dat["dc"], mu)))
        p = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        if C4 is None:
            C4c = KF.L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1,
                                  m_res=KF.MRES[res], q2_m=KF.Q2)
            Lh = KF.J8._safe_chol(C4c)
        else:
            Lh = C4[k]
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"],
                       dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
        out.extend(list(np.linalg.solve(Lh, d4)))
        sig = max(KF.L.TAIL_SIGMA * N_m0[c], 1.0)
        out.append((N_c - N_m) / sig)
    out.extend(list(theta / KF.PRIOR))
    for c in cells:
        out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd)
    return np.array(out)


def r_dev(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(residuals_dev(KB.block_par(x, res), res, b["recs"], b["data"], b["base"],
                                 b["der"], b["S"], b["N_m0"], b["C4"]))
    return np.concatenate(out)


def jac_dev(x, ctx):
    st = np.zeros(x.size)
    st[:12] = 1e-3 * np.array(KF.PRIOR, float)
    for res in RES:
        st[KB.SL[res]] = KF.steps_of(KB.block_par(x, res), res)[12:]
    J = np.zeros((r_dev(x, ctx).size, x.size))
    for j in range(x.size):
        pp, pm = x.copy(), x.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (r_dev(pp, ctx) - r_dev(pm, ctx)) / (2 * st[j])
    return J


def gn_dev(x0, ctx, iters=40, tol=1e-2):
    x = np.array(x0, float)
    it, mv = 0, None
    for it in range(iters):
        r0 = r_dev(x, ctx)
        J = jac_dev(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        if mv < tol:
            break
    return x, it + 1, mv


def stats_dev(x, ctx):
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(KB.block_par(x, res), res, b["recs"], b["data"], b["base"],
                               b["der"], b["S"])
    r0 = r_dev(x, ctx)
    J = jac_dev(x, ctx)
    cov = KF.scaled_cov(J.T @ J)
    sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    return {"chi2": float(r0 @ r0), "ndf": int(r0.size - x.size), "sigma": sig}


def toy_gauss(recs, res, base, der, S, rng, par_truth, floor, mode="poisson"):
    cells = KF.CELLS[res]
    theta, Lr, per = KF.unpack(par_truth, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = {}
    for c, rec in zip(cells, recs):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        mu_c = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        if mode == "gauss":
            sd_c = np.sqrt(mu_c + np.maximum(kv, 0.0) ** 2 * rec["sc"])
            out[c] = {"dc": np.clip(mu_c + sd_c * rng.normal(size=mu_c.size), 0, None)}
        else:
            out[c] = {"dc": rng.poisson(mu_c).astype(float)}
        p4 = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        C4 = np.array(KF.L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1,
                                      m_res=KF.MRES[res], q2_m=KF.Q2), float)
        if floor:
            C4[1, 1] += floor ** 2
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
        draw = mu4 + (KF.J8._safe_chol(C4) @ rng.normal(size=4))
        out[c]["n_tot"] = float(draw[0])
        out[c]["mom"] = draw[1:]
    return out


def oracle_sd(recs, res, par_truth):
    theta, Lr, per = KF.unpack(par_truth, res)
    lst = []
    for c, rec in zip(KF.CELLS[res], recs):
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        lst.append(np.sqrt(mu + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
    return lst


def start_par(x_truth):
    x = np.array(x_truth, float)
    x[:12] = 0.0
    return x


def make_ctx():
    ctx = {r: KB.setup(r) for r in RES}
    ctx["sd"] = None
    return ctx


def pull_one(x_truth, delta, rng, ctx, args):
    x_t = np.array(x_truth, float) + np.concatenate([np.asarray(delta, float),
                                                     np.zeros(x_truth.size - 12)])
    fl = {r: (FLOOR[r] if args.floor == "on" else 0.0) for r in RES}
    sd_true = {}
    for res in RES:
        b = ctx[res]
        pt = KB.block_par(x_t, res)
        toy = toy_gauss(b["recs"], res, b["base"], b["der"], b["S"], rng, pt, fl[res], args.toy)
        b["data"] = toy
        b["N_m0"] = {c: float(pt[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}
        sd_true[res] = oracle_sd(b["recs"], res, pt)
    x0 = start_par(x_t)
    if args.world == "dev":
        KB.refreeze(x0, ctx)
        x1, it1, _ = gn_dev(x0, ctx, iters=args.iters, tol=args.tol)
        st = stats_dev(x1, ctx)
        theta, sig, chi2, ndf = x1[:12], st["sigma"][:12], st["chi2"], st["ndf"]
        iters_used = [int(it1)]
    else:
        ctx["sd"] = sd_true if args.oracle_sd else None
        KB.refreeze(x0, ctx)
        x1, _, it1, _, _ = KB.gn(x0, ctx, iters=args.iters, tol=args.tol)
        if args.oracle_sd:
            x2, it2 = x1, 0
        else:
            ctx["sd"] = KB.sd_of(x1, ctx)
            x2, _, it2, _, _ = KB.gn(x1, ctx, iters=args.iters, tol=args.tol)
        st = KB.stats(x2, ctx, True)
        theta, sig, chi2, ndf = x2[:12], st["sigma"][:12], st["chi2"], st["ndf"]
        iters_used = [int(it1), int(it2)]
    pull = (theta - x_t[:12]) / np.maximum(sig, 1e-300)
    return {"theta": theta.tolist(), "sigma": sig.tolist(), "pull": pull.tolist(),
            "chi2": chi2, "ndf": ndf, "iters": iters_used}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="ney", choices=("ney", "dev"))
    ap.add_argument("--toy", default="poisson", choices=("poisson", "gauss"))
    ap.add_argument("--floor", default="on", choices=("on", "off"))
    ap.add_argument("--oracle-sd", action="store_true")
    ap.add_argument("--toys", type=int, default=3)
    ap.add_argument("--seed", type=int, default=992000)
    ap.add_argument("--out", default="")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--tol", type=float, default=1e-2)
    ap.add_argument("--data", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x_truth = np.array(base["par"], float)
    for r in RES:
        KF.MEAN_FLOOR[r] = FLOOR[r]
    if a.data:
        ctx = make_ctx()
        KB.refreeze(x_truth, ctx)
        r0 = r_dev(x_truth, ctx)
        print("data start chi2(dev) %.2f  ndf %d" % (float(r0 @ r0), r0.size - x_truth.size), flush=True)
        x1, it, mv = gn_dev(x_truth, ctx, iters=a.iters, tol=a.tol)
        st = stats_dev(x1, ctx)
        d = (x1[:12] - x_truth[:12]) / np.maximum(st["sigma"][:12], 1e-300)
        print("data dev chi2 %.2f iters %d  max|dtheta| %.2f sigma" % (st["chi2"], it, np.abs(d).max()), flush=True)
        out = {"world": "data", "par": x1.tolist(), "sigma": st["sigma"].tolist(),
               "chi2": st["chi2"], "ndf": st["ndf"], "iters": int(it), "move_vs_kbase": d.tolist()}
        if a.out:
            json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"), indent=1)
        return
    rng = np.random.default_rng(a.seed)
    ctx = make_ctx()
    runs = []
    tag = "%s_%s_%s%s" % (a.world, a.toy, a.floor, "_oracle" if a.oracle_sd else "")
    for i in range(a.toys):
        r = pull_one(x_truth, np.zeros(12), rng, ctx, a)
        runs.append(r)
        print("  %s toy %d  max|pull| %.2f  iters %s" % (tag, i, float(np.max(np.abs(r["pull"]))), r["iters"]), flush=True)
    pulls = np.array([r["pull"] for r in runs])
    print("world %s toys %d total %.1f s" % (tag, a.toys, time.time() - t0), flush=True)
    print("mean  " + " ".join("%+.2f" % v for v in pulls.mean(axis=0)), flush=True)
    print("width " + " ".join("%.2f" % v for v in pulls.std(axis=0, ddof=1)), flush=True)
    out = {"world": tag, "toys": a.toys, "seed": a.seed, "names": list(KF.NAMES),
           "mean": pulls.mean(axis=0).tolist(), "width": pulls.std(axis=0, ddof=1).tolist(),
           "pulls": pulls.tolist(), "seconds": time.time() - t0}
    if a.out:
        json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
