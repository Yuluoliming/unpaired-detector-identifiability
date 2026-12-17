# -*- coding: utf-8 -*-
"""The model's twelve derivatives: how each cell's window count, mean, variance and charge respond to theta.

Central differences with common random numbers (the same index subset and the same chunk seeds at every theta), so
the difference is a derivative of the layer, not of the sampling.  theta runs in fsh2's order:
a_g0, kappa_g0, c_g0, s_g0, d_g0, eps_g0, a_g1, kappa_g1, c_g1, s_g1, d_g1, eps_g1.

Known answers, written before the run:
  L1  at theta = 0 the window fractions equal fcons_z.json's / jpsi_weights_v5_layerb.json's to 1e-6 (the same pool,
      weights and seed as the layer, so the difference is the strided subset only - reported, the full-pool run
      kbackend_theta0.json is the exact one);
  L2  the affine model at a test point inside the fit's own range (every parameter at a tenth of its prior, signs
      alternating) reproduces a direct build's moments: the window mean to 1e-4 GeV, the variance to 1e-3 GeV^2, the
      count fraction to 1e-4, the charge to 1e-6;
  L3  the derivative from a step and from half that step agree to 20 per cent on every parameter whose moment change
      exceeds ten times the numerical noise.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"), os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"), os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL
import kbackend as KB

STEP_FRACTION = float(os.environ.get("KT_STEP", "0.1"))


def theta_vec(k=None, value=0.0):
    t = np.zeros(12)
    if k is not None:
        t[k] = value
    return t


def moments_of(sums):
    return {int(c): {"fw": d["n_win"] / d["n_tot"] if d["n_tot"] else 0.0,
                     "mean": d["sum_m"] / d["n_win"] if d["n_win"] else float("nan"),
                     "var": (d["sum_m2"] / d["n_win"] - (d["sum_m"] / d["n_win"]) ** 2) if d["n_win"] else float("nan"),
                     "charge": d["sum_q"] / d["n_win"] if d["n_win"] else float("nan"),
                     "n": d["n_win"]}
            for c, d in sums.items()}


def diff(a, b, h):
    out = {}
    for c in a:
        out[c] = {}
        for key in ("fw", "mean", "var", "charge", "n"):
            out[c][key] = (b[c][key] - a[c][key]) / (2.0 * h)
    return out


def main():
    stride = int(os.environ.get("KT_STRIDE", "8"))
    priors = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
    z, j, wj = BL.pools()
    res_list = tuple(os.environ.get("KT_RES", "Z,J").split(","))
    out = {"stride": stride, "step_fraction": STEP_FRACTION, "priors": priors.tolist(), "res": {}}
    for res in res_list:
        pool = z if res == "Z" else j
        idx = np.arange(0, pool["n"], stride)
        base_sums, meta = KB.model_cell_sums(res, z, j, wj, None, 1, stride, idx=idx)
        base = moments_of(base_sums)
        der, hstep = {}, {}
        for k in range(12):
            h = STEP_FRACTION * priors[k]
            hstep[k] = h
            sp, _ = KB.model_cell_sums(res, z, j, wj, theta_vec(k, +h), 1, stride, idx=idx)
            sm, _ = KB.model_cell_sums(res, z, j, wj, theta_vec(k, -h), 1, stride, idx=idx)
            der[k] = diff(moments_of(sm), moments_of(sp), h)
            print("res %s param %2d done" % (res, k), flush=True)
        # L3: the same derivatives at half the step
        der_half = {}
        for k in range(12):
            h2 = 0.5 * hstep[k]
            sp, _ = KB.model_cell_sums(res, z, j, wj, theta_vec(k, +h2), 1, stride, idx=idx)
            sm, _ = KB.model_cell_sums(res, z, j, wj, theta_vec(k, -h2), 1, stride, idx=idx)
            der_half[k] = diff(moments_of(sm), moments_of(sp), h2)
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
        # L2: direct build at a mixed test point inside the fit's range versus the affine prediction
        t_test = 0.1 * priors * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0])
        direct, _ = KB.model_cell_sums(res, z, j, wj, t_test, 1, stride, idx=idx)
        dm = moments_of(direct)
        l2 = {"mean": 0.0, "var": 0.0, "fw": 0.0, "charge": 0.0}
        for c in base:
            for key in ("fw", "mean", "var", "charge"):
                pred = base[c][key] + sum(der[k][c][key] * t_test[k] for k in range(12))
                l2[key] = max(l2[key], abs(pred - dm[c][key]))
        out["res"][res] = {
            "base": {str(c): {k: float(v) for k, v in d.items()} for c, d in base.items()},
            "d": {str(k): {str(c): {kk: float(vv) for kk, vv in d.items()} for c, d in der[k].items()}
                  for k in der},
            "h": {str(k): hstep[k] for k in hstep},
            "test_theta": t_test.tolist(),
            "L2_direct": {str(c): {k: float(v) for k, v in d.items()} for c, d in dm.items()},
            "L2_abs_error": l2,
            "L3_step_ratio_median": l3,
            "d_half": {str(k): {str(c): {kk: float(vv) for kk, vv in d.items()} for c, d in der_half[k].items()}
                       for k in der_half},
            "meta": meta,
        }
        print("%s: L2 absolute error at the small test point %s" % (res, {k: "%.2e" % v for k, v in l2.items()}),
              flush=True)
        print("%s: L3 step-ratio medians %s" % (res, {k: round(v, 3) for k, v in l3.items()}), flush=True)
    json.dump(out, open(os.path.join(HERE, os.environ.get("KT_OUT", "ktheta.json")), "w"), indent=1)
    print("written", os.environ.get("KT_OUT", "ktheta.json"))


if __name__ == "__main__":
    main()
