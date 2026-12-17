# -*- coding: utf-8 -*-
"""The data-stage injection test on the one-prior baseline, with the roster of five (Ziqing, 2026-12-02:
"你用五项去跑").

Protocol v2 unchanged (kruninj2.py is imported for its set-up: the aligned toy, the mean floor on both sides,
the calibration likelihood without the theta rows and without the tail rows).  Three inputs change:

    truth     kbase1.json's solution (prior counted once) instead of kbase.json's;
    sizes     min(3 sigma_joint, 0.5 prior) with kbase1.json's sigma;
    roster    kshare3.json: a_g0, kappa_g0, c_g0, a_g1, kappa_g1 (share_J > 0.5 inside the joint fit).

Seeds are new (the record of 2026-11-30 used 20261210 + i and 20261211 + 10 k + j): zero injection
20261410 + i, group seed 20261411 + 10 k + j, pseudo-experiment seed = group seed * 100000 + i.  The smoke run
uses --seed-base 880000 and is not the record.

Lines (frozen, not changed): 0(e) N pbar^T R^-1 pbar <= 29.8 on the 200 zero-injection pulls; criterion 1 for
each injected parameter, 200 pulls: |mean| <= 0.30, |signed mean| <= 0.30, 108 to 163 inside +-1, at least 175
inside +-1.96.  The combined count is reported, not judged.

Predictions, written before the run (2026-12-02):
  R1  e <= 29.8 (0.9; v2 gave 9.26, the bootstrap null has mean 12.0 and sd 5.0);
  R2  all five entries pass the four lines (0.85);
  R3  the twelve zero-injection pull widths lie in 0.90 to 1.12 (0.8);
  R4  the largest |mean| among the five is at most 0.15 (0.7);
  R5  the two kappa sizes are 3 sigma (0.0187 and 0.0165), the other three are capped at half a prior (1.0).

usage: python -B kruninj3.py --out kinject3.json > _kinj3.log 2>&1
       python -B kruninj3.py --seed-base 880000 --nzero 6 --nper 3 --out _kinject3_smoke.json     (smoke)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kruninj2 as R2          # applies protocol v2's patches at import

KF, KI = R2.KF, R2.KI
SIGNS = (1, -1, 1, -1)
LINE_E = 29.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nzero", type=int, default=200)
    ap.add_argument("--nper", type=int, default=50)
    ap.add_argument("--seed-base", type=int, default=20261410)
    ap.add_argument("--out", default="kinject3.json")
    a = ap.parse_args()
    t0 = time.time()
    sh = json.load(open(os.path.join(HERE, "kshare3.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(HERE, "kbase1.json"), encoding="utf-8"))
    roster = list(sh["roster"])
    x_truth = np.array(base["par"], float)
    sig_joint = np.array(base["sigma"], float)[:12]
    names = list(KF.NAMES)
    prior = np.array(KF.PRIOR, float)
    sizes = {nm: float(min(3.0 * sig_joint[k], 0.5 * prior[k])) for k, nm in enumerate(names)}
    capped = {nm: bool(3.0 * sig_joint[k] > 0.5 * prior[k]) for k, nm in enumerate(names)}
    print("protocol v2; truth kbase1.json; roster %s" % roster, flush=True)
    print("sizes: " + " ".join("%s %.4e%s" % (nm, sizes[nm], " (half prior)" if capped[nm] else " (3 sigma)")
                               for nm in roster), flush=True)
    ctx = KI.make_ctx()
    out = {"names": names, "size": sizes, "capped": capped, "list": roster, "nzero": a.nzero, "nper": a.nper,
           "protocol": "v2 (flat theta, no tail rows, aligned toy); truth and sigma from kbase1.json; roster kshare3.json",
           "seed_base": a.seed_base, "sigma_joint": sig_joint.tolist(), "groups": [], "zero": None}
    pulls0, chi0 = [], []
    for i in range(a.nzero):
        r = KI.pull_one(x_truth, np.zeros(12), np.random.default_rng(a.seed_base + i), ctx)
        pulls0.append(r["pull"])
        chi0.append(r["chi2"] / r["ndf"])
        if (i + 1) % 50 == 0:
            print("  zero %d/%d  %.0f s" % (i + 1, a.nzero, time.time() - t0), flush=True)
    p0 = np.array(pulls0)
    pbar = p0.mean(axis=0)
    e = float(a.nzero * pbar @ np.linalg.inv(np.corrcoef(p0.T)) @ pbar) if a.nzero > 13 else float("nan")
    out["zero"] = {"seed0": a.seed_base, "pulls": pulls0, "e": e, "line_e": LINE_E,
                   "pull_mean": pbar.tolist(), "pull_width": p0.std(axis=0, ddof=1).tolist(),
                   "in1": [int((np.abs(p0[:, k]) <= 1).sum()) for k in range(12)],
                   "in196": [int((np.abs(p0[:, k]) <= 1.96).sum()) for k in range(12)],
                   "combined_in1": int((np.abs(p0) <= 1).sum()), "chi2_ndf_median": float(np.median(chi0))}
    print("zero: mean  " + " ".join("%+.2f" % v for v in pbar), flush=True)
    print("zero: width " + " ".join("%.2f" % v for v in p0.std(axis=0, ddof=1)), flush=True)
    print("zero: e = %.2f against %.1f  %s; combined |p|<=1 %d of %d; chi2/ndf median %.3f"
          % (e, LINE_E, "pass" if e <= LINE_E else "FAIL", out["zero"]["combined_in1"], p0.size,
             out["zero"]["chi2_ndf_median"]), flush=True)
    for nm in roster:
        k = names.index(nm)
        for j in range(4):
            seed = a.seed_base + 1 + 10 * k + j
            delta = np.zeros(12)
            delta[k] = SIGNS[j] * sizes[nm]
            pulls = [KI.pull_one(x_truth, delta, np.random.default_rng(seed * 100000 + i), ctx)["pull"]
                     for i in range(a.nper)]
            sp = np.array(pulls)[:, k]
            out["groups"].append({"name": nm, "index": k, "sign": SIGNS[j], "size": float(delta[k]), "seed": seed,
                                  "pulls": pulls, "self_mean": float(sp.mean())})
            json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
            print("  %-9s sign %+d  self mean %+.3f  (%.0f s)" % (nm, SIGNS[j], sp.mean(), time.time() - t0), flush=True)
    crit = []
    n = 4 * a.nper
    for nm in roster:
        k = names.index(nm)
        gs = [g for g in out["groups"] if g["name"] == nm]
        allp = np.concatenate([np.array(g["pulls"])[:, k] for g in gs])
        signed = np.concatenate([[g["sign"]] * len(g["pulls"]) for g in gs]) * allp
        row = {"name": nm, "n": int(allp.size), "mean": float(allp.mean()), "signed_mean": float(signed.mean()),
               "width": float(allp.std(ddof=1)),
               "in1": int(np.sum(np.abs(allp) <= 1.0)), "in196": int(np.sum(np.abs(allp) <= 1.96))}
        row["lines"] = {"mean": abs(row["mean"]) <= 0.30, "signed_mean": abs(row["signed_mean"]) <= 0.30,
                        "in1": 108 * n / 200 <= row["in1"] <= 163 * n / 200, "in196": row["in196"] >= 175 * n / 200}
        row["pass"] = bool(all(row["lines"].values()))
        crit.append(row)
        print("  crit %-9s n %d mean %+.3f signed %+.3f width %.2f |p|<=1 %d |p|<=1.96 %d  %s"
              % (nm, row["n"], row["mean"], row["signed_mean"], row["width"], row["in1"], row["in196"],
                 "pass" if row["pass"] else "FAIL"), flush=True)
    out["criterion1"] = crit
    out["verdict"] = {"e_pass": bool(e <= LINE_E), "criterion1_pass": bool(all(r["pass"] for r in crit)),
                      "injected_combined_in1": int(sum(r["in1"] for r in crit)), "injected_n": int(sum(r["n"] for r in crit))}
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
    print("verdict %s   wrote %s  %.0f s" % (out["verdict"], a.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
