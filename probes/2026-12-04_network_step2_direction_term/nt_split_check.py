# -*- coding: utf-8 -*-
"""The split factor f = sigma_ind / sqrt(sigma_ind^2 + sigma_cor^2) against the full simulation's own numbers, cell by cell.

Label: probe; my check (Fable), no second implementation.
Reads only the stored table of fd_measure.json (40 cells: 4 classes of |eta| x 10 bins of pT; open-data record 12353).
Per cell the simulation gives, measured directly:
    sigma68_dphi_rad                the central-68% half-width of the TOTAL dphi (what the kernel's quantile tables hold)
    sigma68_dphi_independent_rad    the same for the part of dphi that is independent of the curvature error
so   f_direct = independent / total     is the factor by which the kernel's own dphi has to shrink.
The model does not have the total in its map; it uses
    f_model  = independent / sqrt(independent^2 + (KB r_p sigma68(dpT/pT) / pT)^2)      (nt_model.ChainT.__init__)
The two differ where the distributions are not Gaussian (half-widths do not add in quadrature).

Known answer, written before the run (2026-12-04): |f_model - f_direct| below 0.02 in every cell with mean pT below 60 GeV
(the lines of KS1 and KS2 in nt_run.py are on the pools; this one is on the formula).
usage: python -B nt_split_check.py   ->   nt_split_check.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "2026-12-04_fullsim_direction_curvature", "fd_measure.json")
LINE, PT_MAX = 0.02, 60.0


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    kb = d["KB_GeV_per_cm"]
    rows = []
    for c in d["table"]:
        ind, tot, pt = c["sigma68_dphi_independent_rad"], c["sigma68_dphi_rad"], c["mean_pT_GeV"]
        cor = kb * c["r_p_cm"] * c["sigma68_relative_pT"] / pt
        rows.append({"abs_eta": c["abs_eta"], "pt": c["pt"], "mean_pT_GeV": pt, "n": c["n"], "f_direct": ind / tot, "f_model": ind / float(np.hypot(ind, cor)),
                     "total_from_quadrature_over_total": float(np.hypot(ind, cor)) / tot})
    for r in rows:
        r["f_model_minus_f_direct"] = r["f_model"] - r["f_direct"]
    def band(lo, hi):
        s = [r for r in rows if lo <= r["mean_pT_GeV"] < hi]
        v = np.array([r["f_model_minus_f_direct"] for r in s])
        return {"cells": len(s), "f_direct_range": [min(r["f_direct"] for r in s), max(r["f_direct"] for r in s)], "f_model_range": [min(r["f_model"] for r in s), max(r["f_model"] for r in s)],
                "largest_abs_difference": float(np.abs(v).max()), "mean_difference": float(v.mean())}
    bands = {"mean pT 5 to 30 GeV (J/psi muons)": band(5.0, 30.0), "mean pT 30 to 60 GeV (Z muons)": band(30.0, 60.0), "mean pT above 60 GeV": band(60.0, 1e9)}
    worst = max(abs(r["f_model_minus_f_direct"]) for r in rows if r["mean_pT_GeV"] < PT_MAX)
    out = {"label": "probe; the split factor's formula against the full simulation's directly measured half-widths", "source": "probes/2026-12-04_fullsim_direction_curvature/fd_measure.json -> table",
           "KB_GeV_per_cm": kb, "bands": bands, "known_answer": {"largest_abs_difference_below_60_GeV": worst, "line": LINE, "pass": bool(worst < LINE)}, "cells": rows}
    json.dump(out, open(os.path.join(HERE, "nt_split_check.json"), "w", encoding="utf-8"), indent=1)
    for k, b in bands.items():
        print("%-36s cells %2d | f direct %.3f to %.3f | f model %.3f to %.3f | largest |difference| %.4f | mean %+.4f"
              % (k, b["cells"], b["f_direct_range"][0], b["f_direct_range"][1], b["f_model_range"][0], b["f_model_range"][1], b["largest_abs_difference"], b["mean_difference"]))
    print("known answer: largest |difference| below %.0f GeV %.4f (line %.2f) -> %s" % (PT_MAX, worst, LINE, out["known_answer"]["pass"]))


if __name__ == "__main__":
    main()
