# -*- coding: utf-8 -*-
"""Known answer KJ2 for gt_run_jweight.py: the patch removes the pass weight of the J/psi model and nothing else.

Builds the J/psi chain twice in one process, once as it is and once with the patch of gt_run_jweight.py
(`DA.eps_net` replaced by one).  PROBE; smoke pools are enough (NC_SMOKE=1); GPU or CPU.

KJ2 (written 2026-12-09 before the run) passes when all of these hold:
  a  the patched function was called exactly once per chain build;
  b  the ratio (weights as they are) / (patched weights) lies in (0, 1] for every pair with a positive patched weight,
     and no pair has a positive weight in one and a zero weight in the other;
  c  that ratio equals the pass probability computed directly with the unpatched function, largest difference
     below 1e-12;
  d  its mean, weighted with the patched weights, lies between 0.80 and 0.90 (the data keep 0.857 of the J/psi pairs
     of the wide window, decision record 2026-12-04; the map underestimates the signal by 0.4%).
     In smoke mode the pool is a subset; d is reported and judged the same way.

usage: [NC_SMOKE=1] python -B gt_run_jweight_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

M, DA = GR.M, GR.DA


def main():
    maps = M.load_map()
    orig = DA.eps_net
    ch0 = M.build_chain("J", maps)
    w0 = ch0.w.detach().cpu().numpy().astype(np.float64)
    del ch0
    calls = []

    def one(net, sc, D, *a, **k):
        calls.append(len(np.asarray(D)))
        return np.ones_like(np.asarray(D, dtype=np.float64))

    DA.eps_net = one
    ch1 = M.build_chain("J", maps)
    w1 = ch1.w.detach().cpu().numpy().astype(np.float64)
    DA.eps_net = orig
    path = GR.ND.NJ.RES["J"]["cache"]
    net, sc = M.P.load_net(os.path.join(M.DS, "ds_pass_net.pt"))
    k = DA.model_kinematics(path)
    eps = np.asarray(orig(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"]), dtype=np.float64)
    pos = w1 > 0
    ratio = np.where(pos, w0 / np.where(pos, w1, 1.0), 0.0)
    out = {"label": "probe; known answer KJ2 of gt_run_jweight.py", "smoke": bool(GR.SMOKE), "pairs": int(w1.size), "pairs_with_weight": int(pos.sum()),
           "calls_of_the_patched_function": len(calls),
           "ratio_min": float(ratio[pos].min()), "ratio_max": float(ratio[pos].max()),
           "pairs_positive_in_one_only": int(((w0 > 0) != pos).sum()),
           "largest_difference_to_the_direct_pass_probability": float(np.max(np.abs(ratio[pos] - eps[pos]))),
           "weighted_mean_pass_probability": float((w1 * eps).sum() / w1.sum()),
           "sum_of_weights": [float(w0.sum()), float(w1.sum())]}
    a = out["calls_of_the_patched_function"] == 1
    b = out["ratio_min"] > 0 and out["ratio_max"] <= 1 + 1e-12 and out["pairs_positive_in_one_only"] == 0
    c = out["largest_difference_to_the_direct_pass_probability"] < 1e-12
    d = 0.80 <= out["weighted_mean_pass_probability"] <= 0.90
    out["KJ2"] = {"a": bool(a), "b": bool(b), "c": bool(c), "d": bool(d), "pass": bool(a and b and c and d)}
    json.dump(out, open(os.path.join(HERE, "gt_run_jweight_check%s.json" % GR.TAG), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
