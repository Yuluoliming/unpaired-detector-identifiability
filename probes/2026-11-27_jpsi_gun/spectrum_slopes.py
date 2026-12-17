# -*- coding: utf-8 -*-
"""Probe (sandbox numbers, not to be quoted): how steeply does the pair-pT spectrum fall, in the data signal and in
the full PYTHIA sample with its physical weights?  Used to choose the range of spectra to give to the J/psi gun.

Both spectra are of selected pairs (both muons pT > 3.5, |eta| < 2.4, twelve cells, window [2.95, 3.25)); the data
signal is sideband-subtracted with the straight line.  A power law dN/dpT ~ pT^-n is fitted to the logarithm of the
content per GeV in bins between 26 and 80 GeV (above the turn-on of the trigger read from the data, 20.5 to 23 GeV)
and, for the full sample only, also between 10 and 20 GeV.  The local index between neighbouring bins is printed
too, because a single power law need not hold.

Written before looking (2026-11-27): the data index above 26 GeV is between 4 and 7; the index of the full sample
with physical weights is within 1 of it; the index of the full sample's rows (no weights) is smaller by 3 to 5
(the bias was pT-hat to the power 5).

usage: python -B spectrum_slopes.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"))
import weight_probe2 as P2  # noqa: E402

EDGES = np.array([10, 12, 14, 16, 18, 20, 26, 28, 30, 33, 36, 40, 45, 50, 60, 80], dtype=np.float64)


def fit(c, v, lo, hi):
    mid = np.sqrt(EDGES[:-1] * EDGES[1:])
    use = (EDGES[:-1] >= lo) & (EDGES[1:] <= hi) & (c > 0)
    y, s = np.log(c[use] / np.diff(EDGES)[use]), np.sqrt(v[use]) / c[use]
    A = np.stack([np.ones(use.sum()), -np.log(mid[use])], axis=1) / s[:, None]
    cov = np.linalg.inv(A.T @ A)
    par = cov @ A.T @ (y / s)
    chi2 = float(np.sum((A @ par - y / s) ** 2))
    local = -np.diff(y) / np.diff(np.log(mid[use]))
    return {"index": float("%.4g" % par[1]), "error": float("%.2g" % np.sqrt(cov[1, 1])), "chi2": float("%.3g" % chi2), "bins": int(use.sum()),
            "local_index_between_neighbouring_bins": [float("%.3g" % x) for x in local]}


def main():
    D, S = P2.load_data(), P2.load_sample()
    out = {}
    h = lambda x, w: np.histogram(x, bins=EDGES, weights=w)[0]
    spectra = {"data_signal": (h(D["pt"], D["w"]), h(D["pt"], D["w"] ** 2)),
               "full_sample_physical_weights": (h(S["pt"], S["g"]), h(S["pt"], S["g"] ** 2)),
               "full_sample_rows": (h(S["pt"], None), h(S["pt"], None))}
    for name, (c, v) in spectra.items():
        out[name] = {"26_to_80": fit(c, v, 26, 80)}
        if name != "data_signal":
            out[name]["10_to_20"] = fit(c, v, 10, 20)
        print(name, json.dumps(out[name]))
    json.dump(out, open(os.path.join(HERE, "spectrum_slopes.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
