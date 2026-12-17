"""Share of the two charge orderings, with and without the requirement that the pair has a decay point.

Probe, data only, no model, no fit.  Added after dc_origin.py and dc_width.py (post hoc; no prediction was written).

Asks: dc_width.py found that 57.9% of the J/psi pairs WITH a decay point have D = phi(mu-) - phi(mu+) > 0 (the two
muons bend away from each other).  Is that imbalance in the data before the requirement, or made by it?  It matters
for the choice "drop the pairs that cannot be moved, or keep them": a model with equal shares of the two orderings
and no ordering-dependent width reads the pooled variance high by <2 x (f+ - f-) + x^2>.

Does: per resonance, wide window of dc_origin.RES, stored mass, the selection of dc_origin.derive (the three onia
require soft muon >= 8 and hard muon >= 13 GeV); barrel = both muons |eta| < 1.2.  Counts D > 0 among (i) all pairs,
(ii) pairs with a decay point, (iii) pairs without; and, of the pairs without, the fraction that lack a usable impact
parameter (the rest fail |sin(phi2 - phi1)| > 1e-3).

Check against stored numbers (not a prediction): dc_origin.json's J/psi barrel counts of pairs without a decay point,
20,319 (D > 0) and 153,831 (D < 0).

Outputs: dc_shares.json, log_shares.txt (written by redirecting stdout).
"""
import json
import os
import sys

import numpy as np

import dc_origin as O

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out, cache = {}, {}
    for name, cfg in O.RES.items():
        if cfg["file"] not in cache:
            cache[cfg["file"]] = O.load(cfg["file"])
        d = O.derive(cache[cfg["file"]], cfg, 1.0)
        lo, hi = cfg["wide"]
        win = (d["m"] >= lo) & (d["m"] < hi)
        pos = d["dphi"] > 0
        for region, sel in (("barrel", d["barrel"]), ("all_eta", np.ones_like(win))):
            s = win & sel
            n, nok = int(s.sum()), int((s & d["ok"]).sum())
            n_pos_without, n_neg_without = int((s & ~d["ok"] & pos).sum()), int((s & ~d["ok"] & ~pos).sum())
            row = dict(pairs=n, pairs_with_decay_point=nok, fraction_with_decay_point=nok / n,
                       share_D_positive_all_pairs=float((s & pos).sum() / n),
                       share_D_positive_with_decay_point=float((s & d["ok"] & pos).sum() / nok),
                       share_D_positive_without_decay_point=n_pos_without / max(n - nok, 1),
                       without_decay_point_D_positive=n_pos_without, without_decay_point_D_negative=n_neg_without,
                       of_those_without_fraction_lacking_an_impact_parameter=float((s & ~d["valid"]).sum() / max(n - nok, 1)))
            out[name + " | " + region] = row
            print(f"{name:12s} {region:8s} pairs {n:9d}   D>0 share: all {row['share_D_positive_all_pairs']:.4f}"
                  f"   with decay point {row['share_D_positive_with_decay_point']:.4f}"
                  f"   without {row['share_D_positive_without_decay_point']:.4f}"
                  f"   | has a decay point {row['fraction_with_decay_point']:.4f}"
                  f"   | of those without: no usable impact parameter {row['of_those_without_fraction_lacking_an_impact_parameter']:.4f}")
    ref = out["J/psi | barrel"]
    same = (ref["without_decay_point_D_positive"], ref["without_decay_point_D_negative"]) == (20319, 153831)
    print("check against dc_origin.json (J/psi barrel, pairs without a decay point: 20,319 and 153,831):", "same" if same else "DIFFERENT",
          (ref["without_decay_point_D_positive"], ref["without_decay_point_D_negative"]))
    out["check_against_dc_origin"] = bool(same)
    with open(os.path.join(HERE, "dc_shares.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
