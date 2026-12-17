# -*- coding: utf-8 -*-
"""Figure of gt_pass.py: the probability that a muon has a global track, and where the per-muon table holds (probe)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-09_global_track_rule")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, INK, GREY = "#0072B2", "#D55E00", "#222222", "#888888"
r = json.load(open(os.path.join(HERE, "gt_pass.json"), encoding="utf-8"))
S = r["simulation"]

fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.0))
a = ax[0, 0]
eta = np.linspace(-2.4, 2.4, 49)
a.step(0.5 * (eta[1:] + eta[:-1]), 100.0 * np.array(S["by_eta_bin_pt_ge_20"]), where="mid", color=BLUE, lw=1.6)
a.axhline(100.0 * S["muons_without_global_track_pt_ge_20"], color=GREY, lw=1.0, ls="--")
a.text(0.98, 0.93, "dashed: all eta together, %.2f%%" % (100.0 * S["muons_without_global_track_pt_ge_20"]), color=INK, fontsize=9, ha="right", transform=a.transAxes)
a.set_xlabel("generated eta of the muon")
a.set_ylabel("muons without a global track [%]")
a.set_title("(a) Full simulation, generated pT >= 20 GeV: where the tracks are lost", fontsize=10)
a.set_ylim(0, None)

a = ax[0, 1]
T = S["factorisation"]["by_reconstructed_mass"]
names = list(T.keys())
x = np.arange(len(names))
a.plot(x, [100.0 * T[n]["observed"] for n in names], "o-", color=BLUE, lw=1.6, ms=6, label="observed in the simulation")
a.plot(x, [100.0 * T[n]["predicted"] for n in names], "s--", color=RED, lw=1.6, ms=6, label="product of the per-muon table (truth kinematics)")
a.set_xticks(x)
a.set_xticklabels(names, rotation=30, fontsize=8)
a.set_xlabel("reconstructed mass of the pair [GeV]")
a.set_ylabel("pairs with two global tracks [%]")
a.set_title("(b) Simulated Z: flat at truth level, not flat in reconstructed mass\n(muons without a global track are measured worse and leave the peak)", fontsize=10)
a.legend(fontsize=8, loc="lower center")

for a, key, title in ((ax[1, 0], "Upsilon1S", "(c) Upsilon(1S) data, above the trigger steps"), (ax[1, 1], "Jpsi", "(d) J/psi data, above the trigger steps")):
    U = r[key]
    labels = list(U.keys())
    x = np.arange(len(labels))
    obs = np.array([U[k]["observed"] for k in labels])
    err = np.array([U[k]["error"] for k in labels])
    tab = np.array([U[k]["table"] for k in labels])
    neg = np.array([k.endswith("D<0") for k in labels])
    a.errorbar(x[~neg], 100.0 * obs[~neg], 100.0 * err[~neg], fmt="o", color=BLUE, ms=6, lw=1.2, label="observed, muons bend apart (D > 0)")
    a.errorbar(x[neg], 100.0 * obs[neg], 100.0 * err[neg], fmt="v", color=RED, ms=7, lw=1.2, label="observed, muons bend towards each other (D < 0)")
    a.plot(x, 100.0 * tab, "_", color=INK, ms=14, mew=1.6, label="per-muon table of the simulation")
    a.set_xticks(x[::2] + 0.5)
    a.set_xticklabels(["cell %s" % k.split()[2] for k in labels[::2]], fontsize=8)
    a.set_ylabel("signal pairs with two global tracks [%]")
    a.set_title(title, fontsize=10)
    a.legend(fontsize=8, loc="lower left")
    a.set_ylim(40 if key == "Jpsi" else 80, 101)
ax[1, 0].set_xlabel("cells 2, 7, 12, 17: mean pT 8-15 GeV; cells 3, 8, 13, 18: 15-40 GeV; |eta| class grows left to right")
ax[1, 1].set_xlabel("same cells")
fig.suptitle("The pass probability of the rule 'both muons have a global track' (probe; one implementation; not results)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(OUT, "pass_probability.png"), dpi=140)
print("written", os.path.join(OUT, "pass_probability.png"))
