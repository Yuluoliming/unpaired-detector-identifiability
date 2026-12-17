# -*- coding: utf-8 -*-
"""The null distribution of e = N pbar^T R^-1 pbar under the calibrated protocol, by parametric bootstrap.

e is not distributed as chi2_12: R is estimated from the same 200 pulls, and its eigenvalues run from
0.045 to 2.23 in the frozen protocol.  Here the pulls are resampled from N(0, R) with R taken from the
calibrated 200-toy world (ksbc2_flat_tail.json), which is the protocol we now judge on.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "ksbc2_flat_tail.json"
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    P = np.array(d["pulls"], float)
    n, k = P.shape
    R = np.corrcoef(P, rowvar=False)
    Ri = np.linalg.inv(R)
    rng = np.random.default_rng(995000)
    M = 20000
    es = np.empty(M)
    for i in range(M):
        p = rng.multivariate_normal(np.zeros(k), R, size=n).mean(axis=0)
        es[i] = float(n * p @ Ri @ p)
    obs = float(n * np.array(d["mean"]) @ Ri @ np.array(d["mean"]))
    q95, q997 = np.quantile(es, 0.95), np.quantile(es, 0.997)
    pval = float((es >= obs).mean())
    print("world %s  N %d  observed e %.2f" % (src, n, obs))
    print("bootstrap null: mean %.2f  sd %.2f  q95 %.2f  q99.7 %.2f  (chi2_12 q99.7 = 29.8)"
          % (es.mean(), es.std(), q95, q997))
    print("p(>= observed) %.3f" % pval)
    json.dump({"world": src, "n": n, "observed_e": obs, "null_mean": float(es.mean()),
               "null_sd": float(es.std()), "q95": float(q95), "q997": float(q997),
               "p_value": pval, "n_draws": M, "seed": 995000},
              open(os.path.join(HERE, "ke_null.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()