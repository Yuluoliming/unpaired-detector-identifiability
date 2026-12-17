# -*- coding: utf-8 -*-
"""The data-stage injection test, built on the two-pass baseline (kbase.py).

One pseudo-experiment is: draw both resonances' window data at the data sample size from the baseline solution
(plus, for an injection, the parameter's shift added to the twelve truth values), then run the same two-pass joint
fit the data go through -- pass one with Neyman denominators, the pass-two denominators frozen at the pass-one
solution, errors from the Jacobian at the pass-two solution with the whiteners refrozen there.  The fit starts at
theta = 0 with the per-cell yields of the truth (frozen 6.5's convention: the shift is added to the pseudo-data,
the fit does not know about it).

usage:
    python -B kinject.py --toys 3 --inject none                 # smoke
    python -B kinject.py --toys 200 --inject none --seed 20261210 --out kinject_zero.json
    python -B kinject.py --toys 200 --inject kappa_g0:+1:1.844e-2 --seed ... --out ...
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

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
RES = ("Z", "J")


def make_ctx():
    ctx = {r: KB.setup(r) for r in RES}
    ctx["sd"] = None
    return ctx


def start_par(x_truth):
    """theta = 0, per-cell yields and the background parameters of the truth (frozen 6.5)."""
    x = np.array(x_truth, float)
    x[:12] = 0.0
    return x


def pull_one(x_truth, delta, rng, ctx, iters=40, tol=1e-2, timing=False):
    t0 = time.time()
    x_t = np.array(x_truth, float) + np.concatenate([np.asarray(delta, float), np.zeros(x_truth.size - 12)])
    for res in RES:
        b = ctx[res]
        pt = KB.block_par(x_t, res)
        toy = KF.toy_gauss(b["recs"], res, b["base"], b["der"], b["S"], rng, pt)
        b["data"] = toy
        b["N_m0"] = {c: float(pt[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}
    x0 = start_par(x_t)
    ctx["sd"] = None
    KB.refreeze(x0, ctx)
    x1, h1, it1, mv1, c1 = KB.gn(x0, ctx, iters=iters, tol=tol)
    ctx["sd"] = KB.sd_of(x1, ctx)
    x2, h2, it2, mv2, c2 = KB.gn(x1, ctx, iters=iters, tol=tol)
    st = KB.stats(x2, ctx, True)
    theta = x2[:12]
    sig = st["sigma"][:12]
    pull = (theta - x_t[:12]) / np.maximum(sig, 1e-300)
    out = {"theta": theta.tolist(), "sigma": sig.tolist(), "pull": pull.tolist(),
           "chi2": st["chi2"], "ndf": st["ndf"], "iters": [int(it1), int(it2)],
           "chi2_fit": [c1, c2], "seconds": time.time() - t0}
    if timing:
        print("    pass1 iters %d chi2 %.2f | pass2 iters %d chi2 %.2f | %.1f s"
              % (it1, c1, it2, c2, out["seconds"]), flush=True)
    return out


def parse_inject(s):
    if s in ("none", "", None):
        return None
    name, sign, size = s.split(":")
    return {"name": name, "sign": int(sign), "size": float(size),
            "index": list(KF.NAMES).index(name)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", type=int, default=3)
    ap.add_argument("--inject", default="none")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", default="")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--tol", type=float, default=1e-2)
    a = ap.parse_args()
    t0 = time.time()
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x_truth = np.array(base["par"], float)
    inj = parse_inject(a.inject)
    delta = np.zeros(12)
    if inj:
        delta[inj["index"]] = inj["sign"] * inj["size"]
    rng = np.random.default_rng(a.seed)
    ctx = make_ctx()
    runs = []
    for i in range(a.toys):
        r = pull_one(x_truth, delta, rng, ctx, iters=a.iters, tol=a.tol, timing=True)
        runs.append(r)
        print("  toy %d  max|pull| %.2f  seconds %.1f" % (i, float(np.max(np.abs(r["pull"]))), r["seconds"]),
              flush=True)
    pulls = np.array([r["pull"] for r in runs])
    print("toys %d  mean seconds %.2f  total %.1f s" % (a.toys, float(np.mean([r["seconds"] for r in runs])),
                                                       time.time() - t0), flush=True)
    if a.toys > 1:
        print("pull mean  " + " ".join("%+.2f" % v for v in pulls.mean(axis=0)), flush=True)
        print("pull width " + " ".join("%.2f" % v for v in pulls.std(axis=0, ddof=1)), flush=True)
    out = {"names": list(KF.NAMES), "toys": a.toys, "seed": a.seed, "inject": inj,
           "truth_theta": x_truth[:12].tolist(), "delta": delta.tolist(),
           "runs": runs, "seconds_mean": float(np.mean([r["seconds"] for r in runs])),
           "seconds_total": time.time() - t0}
    if a.out:
        json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"), indent=1)
        print("wrote %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
