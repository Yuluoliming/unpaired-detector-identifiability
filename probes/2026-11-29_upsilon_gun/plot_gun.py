# -*- coding: utf-8 -*-
"""Figure for the Upsilon(1S) gun probe: the reconstructed mass (truth level, FSR only) and the per-cell
window yield.  Reads probe.json and the first smoke bin."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "figures", "2026-11-29_upsilon_gun")
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
POLE = 9.4603

d = json.load(open(os.path.join(HERE, "probe.json"), encoding="utf-8"))
k = sorted(d["files"])[0]
f = d["files"][k]
a = np.fromfile(os.path.join(HERE, "smoke", k), dtype=np.float32).reshape(-1, 16).astype(np.float64)
m = a[:, 0]

cells = [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]
win = [f["per_cell_window"][str(c)] for c in cells]
stp = [f["per_cell_window_steps"][str(c)] for c in cells]

fig = plt.figure(figsize=(12.0, 4.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.075, right=0.985, top=0.82, bottom=0.16, wspace=0.24)

ax = fig.add_subplot(gs[0, 0])
bins = np.linspace(9.30, 9.475, 176)
ax.hist(m, bins=bins, color="#2b6cb0", histstyle=None) if False else ax.hist(m, bins=bins, color="#2b6cb0")
ax.set_yscale("log")
ax.axvline(POLE, color="#2f855a", lw=1.2)
ax.axvline(POLE - 0.120, color="#94a3b8", lw=1.0, ls="--")
ax.axvline(POLE + 0.120, color="#94a3b8", lw=1.0, ls="--")
ax.set_xlabel("reconstructed dimuon mass [GeV]")
ax.set_ylabel("rows per 1 MeV")
ax.set_title("(a) the mass peak is at the pole, the FSR tail is not: mean %.1f MeV below it" % f["mass"]["mean_minus_pdg_MeV"], fontsize=9.5)
ax.text(POLE + 0.004, ax.get_ylim()[1] * 0.30, "PDG pole 9.4603", color="#2f855a", fontsize=8.5)
ax.text(POLE - 0.118, ax.get_ylim()[1] * 0.30, "window +-0.120 (convention only)", color="#475569", fontsize=8.5)

ax2 = fig.add_subplot(gs[0, 1])
x = np.arange(len(cells))
ax2.bar(x - 0.2, win, width=0.4, color="#4a5568", label="in the window, all pairs")
ax2.bar(x + 0.2, stp, width=0.4, color="#dd6b20", label="and above the trigger steps")
ax2.set_xticks(x)
ax2.set_xticklabels(["%d" % c for c in cells], fontsize=8.5)
ax2.set_xlabel("cell (onia grid)")
ax2.set_ylabel("pairs per 20,000 events")
ax2.set_title("(b) the step cut empties the four soft-onium cells again", fontsize=9.5)
ax2.legend(fontsize=8, frameon=False)
ax2.grid(axis="y", color="#e2e8f0", lw=0.6)
ax2.set_axisbelow(True)

fig.suptitle("Upsilon(1S) particle gun: the J/psi recipe works unchanged, and 20 per cent of the rows sit outside +-3 MeV of the pole", fontsize=10.5)
os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "gun_probe.png")
fig.savefig(p, dpi=210)
print("wrote", p, "window", f["in_window"], "stored", f["stored"], "mean_minus_pdg", round(f["mass"]["mean_minus_pdg_MeV"], 2), "median", round(f["mass"]["median_minus_pdg_MeV"], 3), "within3", round(f["mass"]["within_3MeV_of_pdg"], 4))