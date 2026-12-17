# -*- coding: utf-8 -*-
"""Calibration without the twelve theta prior rows. Option (i) of 2026-11-30: the prior rows
stay out of the calibration fit, so a truth that sits many prior widths from zero is not pulled
back by the MAP. Everything else is the aligned world: the toy draws N(mu, mu + k^2 S) and the
mean floor is in the toy as well (kpois.toy_gauss with floor=on, mode=gauss).

PREDICTIONS (written before the run):
P1 dropping the prior rows moves the mean pull of the three shrunk parameters toward zero:
   c_g0 +0.37 -> within +-0.25, d_g0 +0.35 -> within +-0.25, kappa_g1 -0.68 -> within +-0.25.
P2 the width of the prior-dominated parameters grows: eps_g0 0.19 -> >= 0.8, eps_g1 0.13 -> >= 0.8,
   c_g1 0.45 -> >= 0.9, s_g1 0.38 -> >= 0.8 (they are no longer held by the prior).
P3 the six data-determined parameters keep widths 0.85 to 1.15 and means within +-0.25:
   a_g0, kappa_g0, a_g1, kappa_g1, c_g0, d_g0.
P4 the combined metric e = N pbar^T R^-1 pbar drops below 100 but stays above the frozen line 29.8,
   because the null distribution of e is not a chi2_12 quantile.
P5 with the denominators frozen at their true values (--oracle-sd), the kappa_g0 mean moves from
   -0.32 to within +-0.15 if that bias comes from estimating the two-pass denominators; the widths
   stay 0.95 to 1.10.
P6 with the whitening frozen at the truth (--freeze truth), the kappa_g0 mean moves to within
   +-0.15 if the bias comes from evaluating the window covariance at the start point instead of the
   truth; the widths stay 0.95 to 1.10.
P7 with both, every |mean| is within 0.12.
P8 the tail row (N_c - N_m)/sig is also inconsistent with the toy truth, which sits up to 1.5 of its
   prior widths away (t = N_c/N_m = 0.99 to 1.30). Dropping it as well (--drop-tail) moves the
   kappa_g0 mean from -0.32 to within +-0.18 if that is where the residual bias lives; the widths
   stay 0.95 to 1.12 and the c_g1/s_g1 means shrink to within 0.12.
   because the null distribution of e is not a chi2_12 quantile.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import kpois as KP
import kfit as KF
import kbase as KB
RES = KP.RES


DROP = {"theta": True, "tail": False}


def r_of_noprior(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        r = KF.residuals(KB.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"],
                         b["S"], b["N_m0"], b["C4"], None,
                         ctx["sd"][res] if ctx["sd"] else None)
        keep, off = [], 0
        for rec in b["recs"]:
            nb = len(rec["dc"])
            keep.append(r[off:off + nb + 4])
            off += nb + 5
        k = np.concatenate(keep)
        rest = r[off:]
        if DROP["theta"]:
            rest = rest[12:]
        out.append(np.concatenate([k, rest]))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", type=int, default=200)
    ap.add_argument("--seed", type=int, default=994100)
    ap.add_argument("--priors", default="drop", choices=("drop", "keep"))
    ap.add_argument("--drop-tail", action="store_true")
    ap.add_argument("--toy", default="gauss", choices=("gauss", "poisson"))
    ap.add_argument("--out", default="ksbc2_flat.json")
    ap.add_argument("--oracle-sd", action="store_true")
    ap.add_argument("--freeze", default="start", choices=("start", "truth"))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--tol", type=float, default=1e-2)
    a = ap.parse_args()
    t0 = time.time()
    for r in RES:
        for k, v in KP.FLOOR.items():
            KF.MEAN_FLOOR[k] = v
    class A:
        pass
    ar = A()
    ar.world = "ney"; ar.toy = a.toy; ar.floor = "on"; ar.oracle_sd = False
    ar.iters = a.iters; ar.tol = a.tol; ar.oracle_sd = a.oracle_sd
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x_truth = np.array(base["par"], float)
    if a.priors == "drop":
        DROP["tail"] = bool(a.drop_tail)
        KB.r_of = r_of_noprior
    ctx = KP.make_ctx()
    KB.refreeze(x_truth, ctx)
    if a.freeze == "truth":
        KB.refreeze = lambda x, c: None
        KB.stats_hold = True
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(a.toys):
        res = KP.pull_one(x_truth, np.zeros(12), rng, ctx, ar)
        rows.append(res)
        if (i + 1) % 25 == 0:
            print("  %3d/%d  %.0f s" % (i + 1, a.toys, time.time() - t0), flush=True)
    P = np.array([r["pull"] for r in rows])
    p = P.mean(axis=0)
    R = np.corrcoef(P, rowvar=False)
    n = P.shape[0]
    e = float(n * p @ np.linalg.solve(R, p))
    eI = float(n * p @ p)
    out = {"priors": a.priors, "toy": a.toy, "freeze": a.freeze, "oracle_sd": bool(a.oracle_sd), "toys": n, "seed": a.seed, "names": list(KF.NAMES),
           "mean": p.tolist(), "width": P.std(axis=0, ddof=1).tolist(), "pulls": P.tolist(),
           "in1": [int((np.abs(P[:, k]) < 1).sum()) for k in range(12)],
           "in196": [int((np.abs(P[:, k]) < 1.96).sum()) for k in range(12)],
           "e": e, "e_identity": eI, "r_corr": R.tolist(),
           "chi2": [float(r["chi2"]) for r in rows], "ndf": [int(r["ndf"]) for r in rows]}
    print("priors %s  toy %s  toys %d" % (a.priors, a.toy, n))
    print("mean  " + " ".join("%+.2f" % v for v in p))
    print("width " + " ".join("%.2f" % v for v in P.std(axis=0, ddof=1)))
    print("in1   " + " ".join("%d" % v for v in out["in1"]))
    print("chi2/ndf %.3f   e(R) %.2f   e(I) %.2f   line 29.8" % (
          np.mean(out["chi2"]) / np.mean(out["ndf"]), e, eI))
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"), indent=1)
    print("wrote %s  %.0f s" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()