# -*- coding: utf-8 -*-
"""Figure of the charge-row probe: reads qc_run.json (CPU; no torch)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
tag = "_smoke" if "--smoke" in sys.argv else ""
R = json.load(open(os.path.join(HERE, "qc_run%s.json" % tag), encoding="utf-8"))["worlds"]
outdir = os.path.join(ROOT, "figures", "2026-12-09_charge_rows_in_the_chain")
os.makedirs(outdir, exist_ok=True)
x = np.arange(8)
lab = ["%.1f..%.1f" % (-2.4 + 0.6 * i, -1.8 + 0.6 * i) for i in range(8)]
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
a = ax[0, 0]
if "Q0" in R:
    a.bar(x - 0.2, R["Q0"]["without"]["rho"][24:32], 0.4, label="mass rows only", color="#999999")
    a.bar(x + 0.2, R["Q0"]["with"]["rho"][24:32], 0.4, label="with charge rows", color="#1f77b4")
a.axhline(0.316, ls="--", c="k", lw=0.8)
a.axhline(0.949, ls=":", c="k", lw=0.8)
a.set_xticks(x)
a.set_xticklabels(lab, rotation=45, fontsize=7)
a.set_ylabel("posterior / prior of the phi-average of O")
a.set_xlabel("eta of the coarse bin")
a.set_title("(a) what the charge rows see (world Q0)")
a.legend(fontsize=8)
a = ax[0, 1]
if "Q1" in R:
    for k, (lbl, c) in enumerate((("without", "#999999"), ("with", "#1f77b4"))):
        a.errorbar(x + (-0.1 + 0.2 * k), np.array(R["Q1"][lbl]["centre"][24:32]) * 1e3, yerr=np.array(R["Q1"][lbl]["sd_post"][24:32]) * 1e3, fmt="o", c=c, label=lbl + " (centre, posterior sd)")
    a.axhline(1.0, c="r", lw=1, label="injected 1e-3")
if "Q2" in R:
    for k, (lbl, c) in enumerate((("without", "#bbbbbb"), ("with", "#2ca02c"))):
        a.errorbar(x + (-0.1 + 0.2 * k), np.array(R["Q2"][lbl]["centre"][24:32]) * 1e3, yerr=np.array(R["Q2"][lbl]["sd_post"][24:32]) * 1e3, fmt="s", c=c, label="Q2 " + lbl)
    a.step(np.r_[x - 0.5, 7.5], np.r_[np.array(R["Q2"]["truth"][24:32]) * 1e3, R["Q2"]["truth"][31] * 1e3], where="post", c="r", lw=1)
a.set_xticks(x)
a.set_xticklabels(lab, rotation=45, fontsize=7)
a.set_ylabel("recovered phi-average of O [1e-3]")
a.set_xlabel("eta of the coarse bin")
a.set_title("(b) recovered against injected (Q1 common d, Q2 step)")
a.legend(fontsize=7)
a = ax[1, 0]
if "Q3" in R:
    for k, (lbl, c) in enumerate((("without", "#999999"), ("with", "#d62728"))):
        a.errorbar(x + (-0.1 + 0.2 * k), np.array(R["Q3"][lbl]["centre"][24:32]) * 1e4, yerr=np.array(R["Q3"][lbl]["sd_post"][24:32]) * 1e4, fmt="o", c=c, label=lbl)
    a.axhline(0.0, c="k", lw=0.6)
    a.set_ylabel("faked phi-average of O [1e-4]")
a.set_xticks(x)
a.set_xticklabels(lab, rotation=45, fontsize=7)
a.set_xlabel("eta of the coarse bin")
a.set_title("(c) Q3: what a 1% charge-dependent efficiency at 20 GeV fakes")
a.legend(fontsize=8)
a = ax[1, 1]
if "Q4" in R:
    mv = (np.array(R["Q4"]["with"]["centre"][0:24]) - np.array(R["Q4"]["without"]["centre"][0:24])) / np.array(R["Q4"]["without"]["sd_post"][0:24])
    a.bar(np.arange(24), mv, color=["#1f77b4"] * 8 + ["#ff7f0e"] * 8 + ["#2ca02c"] * 8)
    a.axhline(0.3, ls="--", c="k", lw=0.8)
    a.axhline(-0.3, ls="--", c="k", lw=0.8)
a.set_ylabel("move when the rows are added [posterior errors]")
a.set_xlabel("reading: scale (blue), K (orange), L (green), 8 eta bins each")
a.set_title("(d) Q4: do the other readings move?")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "charge_rows%s.png" % tag), dpi=130)
print("saved", os.path.join(outdir, "charge_rows%s.png" % tag))
