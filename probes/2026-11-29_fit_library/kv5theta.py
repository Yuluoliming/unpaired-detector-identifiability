# -*- coding: utf-8 -*-
"""The J/psi model's twelve derivatives with the fifth-version weights: is the pool's old recipe the reason the
data fit does not close?

The J/psi fit on the data has chi2/ndf 1.281 (mean floor on) with the window-mean rows pulling +-4 to 6 sigma in
alternating cells and eps_g0 at six times its prior.  The model side of that fit is the cached JPG1M-r pool
(model_hi_000_100.npz) weighted with the OLD step4 recipe (jpsi_weight_recipe.npz), while the data stage's nominal
weight is the fifth version (jpsi_weight_recipe_v5.npz).  kv5.py measured what the version does to the window
moments at stride 20: the mean moves by at most 0.14 MeV and the variance by at most 1.9 per cent (cells 17, 18).
This script rebuilds the SAME pool with the fifth-version weights and repeats ktheta_full.json's pass on it, so the
fit can be redone with the nominal weight and the difference attributed.

Rows are the first 10,000,000 of the cache's above-step entries, exactly as kbackend/kv5 built them.

Known answers, written before the run:
  L1  the theta = 0 moments from the new base run at stride 1 must equal kv5_shift.json's "v5" cells to 1e-6
      relative (the same pool, weights and seed; the old run was at stride 20, so this is a weak but real check);
  L2  the affine model at the test point (0.1 prior, alternating signs) reproduces a direct build: the window mean
      to 1e-4 GeV, the variance to 1e-3 GeV^2, the count fraction to 1e-4;
  L3  the derivative from the step and from half the step agree to 20 per cent on every parameter whose moment
      change exceeds ten times the numerical noise (ktheta.py's rule).

Usage: python kv5theta.py    (GPU).  Writes ktheta_v5_J.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kbackend as KB
import ktheta as KT
import kv5

STEP_FRACTION = float(os.environ.get("KT_STEP", "0.01"))
STRIDE_DER = int(os.environ.get("K5_STRIDE", "2"))


def pool_with_weights():
    M = kv5.load_model()
    w_old = kv5.weights_old(M)
    rec5 = np.load(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz"))
    w5 = kv5.weights_v5(M, rec5)
    keep = np.flatnonzero(w_old > 0)[:10000000]
    cj = lambda a_, b_: np.concatenate([M[a_][keep], M[b_][keep]])
    j = {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8),
         "pt": cj("pt1", "pt2").astype(np.float32), "gpt": cj("pt1", "pt2").astype(np.float64),
         "eta": cj("eta1", "eta2").astype(np.float32), "phi": cj("phi1", "phi2").astype(np.float32)}
    w = w5[keep].astype(np.float64)
    print("pool %d rows, w5>0 %d, w5 mean %.5f" % (j["n"], int((w > 0).sum()), float(w.mean())), flush=True)
    del M
    return j, w


def main():
    priors = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
    j, w = pool_with_weights()
    out = {"res": "J", "step_fraction": STEP_FRACTION, "stride_der": STRIDE_DER, "priors": priors.tolist()}

    base1, meta1 = KB.model_cell_sums("J", None, j, None, None, 1, 1, w_override=w)
    out["theta0"] = {str(c): {k: float(v) for k, v in d.items()} for c, d in KB.moments(base1, "J").items()}
    print("stride-1 base done", flush=True)

    idx = np.arange(0, j["n"], STRIDE_DER)
    base_sums, meta = KB.model_cell_sums("J", None, j, None, None, 1, STRIDE_DER, idx=idx, w_override=w)
    base = KT.moments_of(base_sums)
    out["base"] = {str(c): {k: float(v) for k, v in d.items()} for c, d in base.items()}
    out["meta"] = meta
    print("stride-%d base done" % STRIDE_DER, flush=True)

    der, hstep = {}, {}
    for k in range(12):
        h = STEP_FRACTION * priors[k]
        hstep[k] = h
        sp, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, +h), 1, STRIDE_DER, idx=idx, w_override=w)
        sm, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, -h), 1, STRIDE_DER, idx=idx, w_override=w)
        der[k] = KT.diff(KT.moments_of(sm), KT.moments_of(sp), h)
        print("param %2d done" % k, flush=True)
    der_half = {}
    for k in range(12):
        h2 = 0.5 * hstep[k]
        sp, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, +h2), 1, STRIDE_DER, idx=idx, w_override=w)
        sm, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, -h2), 1, STRIDE_DER, idx=idx, w_override=w)
        der_half[k] = KT.diff(KT.moments_of(sm), KT.moments_of(sp), h2)
    l3 = {}
    for k in range(12):
        ratios = []
        for c in base:
            for key in ("mean", "var"):
                a_, b_ = der[k][c][key], der_half[k][c][key]
                big = max(abs(a_), abs(b_))
                if big > 0 and (key == "mean" and big > 1e-6 or key == "var" and big > 1e-5):
                    ratios.append(b_ / a_)
        l3[str(k)] = float(np.median(ratios)) if ratios else float("nan")

    t_test = 0.1 * priors * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0])
    direct, _ = KB.model_cell_sums("J", None, j, None, t_test, 1, STRIDE_DER, idx=idx, w_override=w)
    dm = KT.moments_of(direct)
    l2 = {"mean": 0.0, "var": 0.0, "fw": 0.0, "charge": 0.0}
    for c in base:
        for key in ("fw", "mean", "var", "charge"):
            pred = base[c][key] + sum(der[k][c][key] * t_test[k] for k in range(12))
            l2[key] = max(l2[key], abs(pred - dm[c][key]))

    # L1: against kv5_shift.json's stride-20 v5 cells (weak: different stride)
    ref = json.load(open(os.path.join(HERE, "kv5_shift.json"), encoding="utf-8"))
    l1 = {}
    for c in base:
        r = ref["v5"].get(str(float(c)))
        if r is None or not np.isfinite(r["mean"]):
            continue
        l1[str(c)] = {"mean_rel": abs(base[c]["mean"] - r["mean"]) / abs(r["mean"]),
                      "var_rel": abs(base[c]["var"] - r["var"]) / abs(r["var"]),
                      "fw_rel": abs(base[c]["fw"] - r["fw"]) / abs(r["fw"])}
    out.update({"d": {str(k): {str(c): {kk: float(vv) for kk, vv in d.items()} for c, d in der[k].items()}
                      for k in der},
                "h": {str(k): hstep[k] for k in hstep},
                "test_theta": t_test.tolist(),
                "L2_abs_error": l2, "L2_direct": {str(c): {k: float(v) for k, v in d.items()}
                                                  for c, d in dm.items()},
                "L3_step_ratio_median": l3, "L1_vs_kv5_stride20": l1})
    print("L2 absolute error %s" % {k: "%.2e" % v for k, v in l2.items()}, flush=True)
    print("L3 step-ratio medians %s" % {k: round(v, 3) for k, v in l3.items()}, flush=True)
    print("L1 (stride 1 vs kv5 stride 20) %s" % json.dumps({c: {k: "%.1e" % v for k, v in d.items()}
                                                             for c, d in l1.items()}), flush=True)
    json.dump(out, open(os.path.join(HERE, "ktheta_v5_J.json"), "w", encoding="utf-8"), indent=1)
    print("wrote ktheta_v5_J.json", flush=True)


if __name__ == "__main__":
    main()
