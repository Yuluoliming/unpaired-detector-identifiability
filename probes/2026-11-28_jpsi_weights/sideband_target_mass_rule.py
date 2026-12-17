# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): a rule for the target mass of the opening-angle scaling that needs no
random numbers.

Decision of Ziqing, 2026-11-28: the J/psi main result takes half of the background from each sideband, with the
opening angle of the sideband pairs scaled by the mass.  sideband_angle_scaling.py found that a target mass
drawn from the window's same-sign pairs does better than the fixed 3.10.  A draw needs a seed, which a second
implementation cannot reproduce and which has no reason of its own.  Rule without a seed (quantile mapping):
   per cell and per sideband, order the sideband's pairs by mass (ties: by row order); the pair of rank r
   (0-based) of n gets q = (r + 0.5) / n; its target mass is the q-quantile of the masses of the same-sign pairs
   of the window in that cell: np.interp(q, (j + 0.5) / N, sorted masses).
   dphi' = dphi x target / own mass.
No condition on the muon pT in the ranking or in the same-sign set (all rows of the cell).

Test as before: same-sign pairs above the steps, the window's opening angle against the sidebands' prediction.

Written before looking (2026-11-28, 23:50):
 Q1  the quantile rule gives chi2 (half and half) within 30% of the drawn masses' (9.1/10 and 12.8/8) in both
     groups.  Probability 0.6.
 Q2  no pair above the steps lies in a cell outside the eight.  Probability 0.7.

usage: python -B sideband_target_mass_rule.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sideband_angle_scaling as A  # noqa: E402

W1, J_CELLS, GROUPS = A.W1, A.J_CELLS, A.GROUPS


def quantile_targets(X, SS):
    """Target mass of every row of X (window rows keep their own mass)."""
    t = X["m"].copy()
    for c in np.unique(X["cell"]):
        pool = np.sort(SS["m"][(SS["region"] == 0) & (SS["cell"] == c)])
        if pool.size == 0:
            continue
        qp = (np.arange(pool.size) + 0.5) / pool.size
        for r in (-1, 1):
            k = np.flatnonzero((X["cell"] == c) & (X["region"] == r))
            if k.size == 0:
                continue
            order = np.argsort(X["m"][k], kind="stable")
            q = np.empty(k.size)
            q[order] = (np.arange(k.size) + 0.5) / k.size
            t[k] = np.interp(q, qp, pool)
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OS, SS = A.load_regions_with_mass("dimuon_pairs_v1"), A.load_regions_with_mass("dimuon_pairs_ss_v1")
    res = {}
    for name, X in (("opposite-sign", OS), ("same-sign", SS)):
        ab = W1.above(X)
        out = int((ab & ~np.isin(X["cell"], J_CELLS)).sum())
        res["pairs_above_the_steps_outside_the_eight_cells | " + name] = out
        print("%s pairs above the steps outside the eight cells: %d of %d" % (name, out, int(ab.sum())))
    rng = np.random.default_rng(74280931)
    ab = W1.above(SS)
    side = SS["region"] != 0
    ang = {"scaled to drawn masses": np.where(side, SS["dphi"] * A.drawn_targets(SS, SS, rng) / SS["m"], SS["dphi"]),
           "scaled by the quantile rule": SS["dphi"] * quantile_targets(SS, SS) / SS["m"]}
    edges = np.arange(0.0, 0.31, 0.03)
    print("group | angle of the sideband pairs | pooled | half and half | low only | high only | mean angle: window, low, high")
    for g, cells in GROUPS:
        k = ab & np.isin(SS["cell"], cells)
        for name, a in ang.items():
            h = {r: np.histogram(a[k & (SS["region"] == r)], bins=edges)[0].astype(np.float64) for r in (0, -1, 1)}
            n = h[0].sum()
            pred = {"pooled": (h[-1] + h[1]) * n / (h[-1] + h[1]).sum(), "half and half": 0.5 * n * (h[-1] / h[-1].sum() + h[1] / h[1].sum()),
                    "low only": h[-1] * n / h[-1].sum(), "high only": h[1] * n / h[1].sum()}
            vpred = {"pooled": (h[-1] + h[1]) * (n / (h[-1] + h[1]).sum()) ** 2, "half and half": (0.5 * n) ** 2 * (h[-1] / h[-1].sum() ** 2 + h[1] / h[1].sum() ** 2),
                     "low only": h[-1] * (n / h[-1].sum()) ** 2, "high only": h[1] * (n / h[1].sum()) ** 2}
            use = h[0] > 20
            chi = {p: float(np.sum((h[0] - pred[p])[use] ** 2 / (h[0] + vpred[p])[use])) for p in pred}
            means = [float(a[k & (SS["region"] == r)].mean()) for r in (0, -1, 1)]
            res["%s | %s" % (g, name)] = {"chi2": chi, "bins": int(use.sum()), "mean_window_low_high": means}
            print(" %-5s | %-27s | %6.1f | %6.1f | %6.1f | %6.1f | / %d bins | %.4f %.4f %.4f" % (g, name, chi["pooled"], chi["half and half"], chi["low only"], chi["high only"], use.sum(), *means))
    with open(os.path.join(HERE, "sideband_target_mass_rule.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
