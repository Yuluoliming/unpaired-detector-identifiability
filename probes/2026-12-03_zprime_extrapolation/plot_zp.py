# -*- coding: utf-8 -*-
"""Figure of the Z-prime extrapolation probe (probe, sandbox).  Reads zp_response.json; no arguments."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-03_zprime_extrapolation")
os.makedirs(FIG, exist_ok=True)
d = json.load(open(os.path.join(HERE, "zp_response.json")))
BG, TX = "#fcfcfb", "#333333"
COL = {"V0": "#2a78d6", "V1": "#eb6834", "V2": "#1baf7a"}
Ms = [91, 500, 1000, 2000]
plt.rcParams.update({"text.color": TX, "axes.labelcolor": TX, "xtick.color": TX, "ytick.color": TX, "axes.edgecolor": TX})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=BG)
a = ax[0]
a.set_facecolor(BG)
frac = np.array([d["masses"][str(M)]["muon_pt"]["outside_training_range"]["declared_200"] for M in Ms])
lm = np.log(Ms)
cross = float(np.exp(np.interp(0.5, frac, lm)))
a.axvspan(cross, 3000, color="#999999", alpha=0.18, lw=0)
a.text(cross * 1.05, 11.7, "more than half of the muons\nabove the kernel's 200 GeV range", fontsize=8, va="top")
a.axvline(91.2, color="#999999", lw=0.6, ls=":")
for v in ("V0", "V1", "V2"):
    y = np.array([d["masses"][str(M)]["variants"][v]["all"]["half68"] for M in Ms]) * 100
    if v == "V0":
        s = np.zeros(len(Ms))
    elif v == "V1":
        s = np.array([d["masses"][str(M)]["uncertainty"]["V1"]["params_all_sigma_half68"] for M in Ms]) * 100
    else:
        s = np.array([np.hypot(d["masses"][str(M)]["uncertainty"]["V2"]["params_all_sigma_half68"], d["masses"][str(M)]["uncertainty"]["V2"]["O_draws_sd_half68"]) for M in Ms]) * 100
    a.plot(Ms, y, "o-", color=COL[v], label={"V0": "V0 kernel only", "V1": "V1 kernel + 12-parameter layer", "V2": "V2 no phi map + layer + fields E, O"}[v])
    a.fill_between(Ms, y - 3 * s, y + 3 * s, color=COL[v], alpha=0.25, lw=0)
a.axhspan(4, 8, xmin=0, xmax=1, color="none", ec=TX, hatch="//", alpha=0.15, lw=0)
a.text(95, 7.7, "4-8 %: what a real detector gives (assumed)", fontsize=8, va="top")
a.set_xscale("log")
a.set_xlim(70, 3000)
a.set_ylim(0, 12)
a.set_xlabel("dimuon mass M (GeV; 91 = Z)")
a.set_ylabel("68 % half-width of m_reco / m_true - 1  (%)")
a.set_title("(a) mass resolution of the trained response\nbands: 3 x first-order sigma (V1: all 12 layer parameters; V2: a, kappa, d, eps and O bins)", fontsize=9)
a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8, frameon=False)
b = ax[1]
b.set_facecolor(BG)
xs = (np.arange(12) + 0.5) * 30
for v in ("V1", "V2"):
    r = d["masses"]["1000"]["variants"][v]
    b.plot(xs, np.array(r["phi_all"]["mean_per_bin"]) * 100, "o-", color=COL[v], label="%s, all pairs" % v)
    b.plot(xs, np.array(r["phi_both_below_1.2"]["mean_per_bin"]) * 100, "s--", color=COL[v], label="%s, both |eta| < 1.2" % v)
b.axhline(0, color="#999999", lw=0.6)
b.set_xlabel("phi of the positive muon, kernel frame (degrees from -180)")
b.set_ylabel("mean of m_reco / m_true - 1  (%)")
b.set_title("(b) M = 1000 GeV: mean mass shift versus phi", fontsize=9)
b.legend(fontsize=8, frameon=False)
fig.text(0.5, 0.005, "Probe, sandbox: model-side extrapolation, not validated; no Z' in data.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(FIG, "zprime_extrapolation.png"), dpi=150, facecolor=BG)
print("saved; crossing mass", cross)
