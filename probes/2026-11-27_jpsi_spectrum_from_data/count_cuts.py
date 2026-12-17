# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): how much of the J/psi data is left under each way of cutting at the trigger steps.

Counts are of the data signal (window minus sidebands, straight line), in the twelve cells.  "Effective" is
(sum w)^2 / sum w^2, which is what sets the statistical error after the sideband subtraction.
No prediction: a count.

usage: python -B count_cuts.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-27_jpsi_weighting"))
import weight_probe2 as P2  # noqa: E402

P1 = P2.P1


def main():
    D = P2.load_data()
    lo, hi, w, cell = D["mu_lo"], D["mu_hi"], D["w"], D["cell"]
    tot = w.sum()
    cuts = {
        "all pairs": np.ones(w.size, bool),
        "softer >= 8 and harder >= 13 (above both steps)": (lo >= 8.0) & (hi >= 13.0),
        "softer >= 8.5 and harder >= 13.5 (half a GeV of margin)": (lo >= 8.5) & (hi >= 13.5),
        "softer >= 8 and harder >= 17 (above the third step too)": (lo >= 8.0) & (hi >= 17.0),
        "softer >= 8.5 and harder >= 17.5": (lo >= 8.5) & (hi >= 17.5),
    }
    parts = {
        "softer < 8, harder >= 13": (lo < 8.0) & (hi >= 13.0),
        "softer >= 8, harder < 13": (lo >= 8.0) & (hi < 13.0),
        "softer < 8, harder < 13": (lo < 8.0) & (hi < 13.0),
        "softer >= 8, harder 13 to 17": (lo >= 8.0) & (hi >= 13.0) & (hi < 17.0),
        "softer >= 8, harder >= 17": (lo >= 8.0) & (hi >= 17.0),
    }
    res = {"signal_all": float(tot), "cuts": {}, "parts": {}}
    print("signal pairs, all: %.0f ; window pairs (weight 1): %d ; effective: %.0f" % (tot, int((w > 0).sum()), tot ** 2 / np.sum(w * w)))
    print("\nparts of the data signal:")
    for name, m in parts.items():
        res["parts"][name] = float(w[m].sum() / tot)
        print("  %-34s %9.0f  %.3f" % (name, w[m].sum(), w[m].sum() / tot))
    cells = sorted(int(c) for c in P1.ONIA)
    print("\ncut                                                        signal   share  effective  error x  | per cell: share kept")
    for name, m in cuts.items():
        s, eff = w[m].sum(), w[m].sum() ** 2 / np.sum(w[m] ** 2)
        eff_all = tot ** 2 / np.sum(w * w)
        per = []
        for c in cells:
            a = w[cell == c].sum()
            per.append(w[m & (cell == c)].sum() / a)
        res["cuts"][name] = {"signal": float(s), "share": float(s / tot), "effective": float(eff), "error_factor": float(np.sqrt(eff_all / eff)),
                             "share_kept_per_cell": {str(c): float(x) for c, x in zip(cells, per)}}
        print("  %-56s %8.0f  %.3f  %8.0f   %.2f   | %s" % (name, s, s / tot, eff, np.sqrt(eff_all / eff), " ".join("%.2f" % x for x in per)))
    print("cells: " + " ".join(str(c) for c in cells))
    with open(os.path.join(HERE, "count_cuts.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
