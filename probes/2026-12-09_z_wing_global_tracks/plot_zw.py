# -*- coding: utf-8 -*-
"""Figure of the probe: the Z's excess at 97-101 GeV taken apart.  Reads only the probe's own json and npz files.
usage: python -B plot_zw.py -> figures/2026-12-09_z_wing_global_tracks/z_wing_taken_apart.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zw_global as G  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-09_z_wing_global_tracks")
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
g0, rf, tg = J("zw_global.json"), J("zw_refit.json"), J("zw_tight.json")
z = np.load(os.path.join(HERE, "zw_refit.npz"))
INK, MUTED, GRID = "#1f2933", "#6b7785", "#d9dee3"
C_ALL, C_KER, C_TIGHT, C_SIM = "#b4552d", "#1c6e8c", "#5b8c3a", "#8a8f98"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
REG = ["76-81", "81-85", "85-89", "89-93", "93-97", "97-101", "101-106"]
REG_ALL = ["60-76"] + REG + ["106-120"]
fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6))

# (a) data over model per region
a = ax[0, 0]
series = [("all pairs", rf["variants"]["A"]["groups"]["4+9"], C_ALL, "o", -0.18),
          ("both muons of the kernel's kind (P)", rf["variants"]["P"]["groups"]["4+9"], C_KER, "s", 0.0),
          ("both muons tight (TauPlusX)", rf["tau"]["T"]["groups"]["4+9"], C_TIGHT, "^", 0.18)]
x = np.arange(len(REG))
a.axhline(1.0, color=MUTED, lw=0.8)
a.axvspan(4.5, 5.5, color="#f3ece4", zorder=0)
for name, grp, col, mk, dx in series:
    a.errorbar(x + dx, [grp[r]["ratio"] for r in REG], yerr=[grp[r]["ratio_err"] for r in REG], color=col, marker=mk, ms=5, lw=0, elinewidth=1.2, label=name)
a.set_xticks(x)
a.set_xticklabels(REG)
a.set_xlabel("mass region (GeV)")
a.set_ylabel("(data - background) / model")
a.set_title("(a) Data over model, cells 4 + 9")
a.set_ylim(0.968, 1.056)
a.legend(frameon=False, fontsize=8, loc="upper left")
a.grid(axis="y", color=GRID, lw=0.6)

# (b) residual per 1 GeV bin
b = ax[0, 1]
hist = z["hist_zh"]
for v, col, name in (("A", C_ALL, "all pairs"), ("P", C_KER, "kernel's kind (P)")):
    o, s = z["os_" + v], z["ss_" + v]
    res = np.zeros(60)
    for c in (4, 9):
        i = G.CELLS.index(c)
        f = hist[i][:, 0] / hist[i][:, 0].sum()
        p, _ = G.bin_fit(o[i, 0], s[i, 0], f, G.XN)
        res += o[i, 0] - (p[1] + p[2] * G.XN) * s[i, 0] - p[0] * f
    b.step(G.CEN, res, where="mid", color=col, lw=1.6, label=name)
b.axhline(0.0, color=MUTED, lw=0.8)
b.axvspan(97, 101, color="#f3ece4", zorder=0)
b.set_xlim(80, 110)
b.set_xlabel("dimuon mass (GeV)")
b.set_ylabel("data - background - model (pairs per GeV)")
b.set_title("(b) Residual per 1 GeV bin, cells 4 + 9")
b.legend(frameon=False, fontsize=8, loc="lower right")
b.grid(axis="y", color=GRID, lw=0.6)

# (c) the two classes of pairs, share against mass, data and simulation
c = ax[0, 2]
xr = np.arange(len(REG_ALL))
sd, ss = g0["shares_data"]["cells_4_9"], g0["shares_fullsim"]["cells_4_9"]
c.plot(xr, [100 * sd[r]["share_not_both"] for r in REG_ALL], color=C_ALL, marker="o", ms=4, lw=1.6, label="a muon without a global track: data")
c.plot(xr, [100 * ss[r]["share_not_both"] for r in REG_ALL], color=C_ALL, marker="o", ms=4, lw=1.6, ls="--", mfc="white", label="... full simulation")
c.plot(xr[1:], [100 * tg["regions"][r]["share_data"] for r in REG_ALL[1:]], color=C_TIGHT, marker="^", ms=4, lw=1.6, label="kernel's kind, a muon not tight: data")
c.plot(xr, [100 * tg["regions"][r]["share_simulation"] for r in REG_ALL], color=C_TIGHT, marker="^", ms=4, lw=1.6, ls="--", mfc="white", label="... full simulation")
c.set_xticks(xr)
c.set_xticklabels(REG_ALL, rotation=30)
c.set_xlabel("mass region (GeV)")
c.set_ylabel("share of the pairs in the region (%)")
c.set_title("(c) Two classes of pairs, cells 4 + 9")
c.legend(frameon=False, fontsize=7.5, loc="upper center")
c.grid(axis="y", color=GRID, lw=0.6)

# (d) top-like pairs: the data's surplus at high missing transverse momentum against the simulation
d = ax[1, 0]
m = rf["top"]["missing_transverse_momentum"]["regions"]
xr2 = np.arange(len(REG_ALL))
d.bar(xr2 - 0.2, [m[r]["top_simulation_prediction"] for r in REG_ALL], width=0.4, color=C_SIM, label="top-pair simulation, normalised through the Z peak")
d.errorbar(xr2 + 0.2, [m[r]["surplus"] for r in REG_ALL], yerr=[m[r]["surplus_err"] for r in REG_ALL], color=INK, marker="o", ms=4, lw=0, elinewidth=1.2,
           label="data: surplus over the peak's fraction")
d.axhline(0.0, color=MUTED, lw=0.8)
d.set_xticks(xr2)
d.set_xticklabels(REG_ALL, rotation=30)
d.set_xlabel("mass region (GeV)")
d.set_ylabel("pairs with missing pT > 60 GeV")
d.set_title("(d) Top-like pairs are there, as simulated (variant P)")
d.legend(frameon=False, fontsize=8, loc="upper center")
d.grid(axis="y", color=GRID, lw=0.6)

# (e) the class with a non-tight muon: surplus over the peak's share, data against the simulation's class
e = ax[1, 1]
t = tg["regions"]
xr3 = np.arange(len(REG))
e.bar(xr3 - 0.2, [t[r]["surplus_with_the_simulations_class"] for r in REG], width=0.4, color=C_SIM, label="if data had the simulation's class")
e.bar(xr3 + 0.2, [t[r]["surplus_data"] for r in REG], width=0.4, color=C_TIGHT, label="data (background removed)")
e.errorbar(xr3 + 0.2, [t[r]["surplus_data"] for r in REG], yerr=[t[r]["surplus_data_err"] for r in REG], color=INK, lw=0, elinewidth=1.0)
e.axhline(0.0, color=MUTED, lw=0.8)
e.set_xticks(xr3)
e.set_xticklabels(REG)
e.set_xlabel("mass region (GeV)")
e.set_ylabel("pairs above the peak's share")
e.set_title("(e) Pairs with a non-tight muon: wider in data")
e.legend(frameon=False, fontsize=8, loc="upper left")
e.grid(axis="y", color=GRID, lw=0.6)

# (f) the budget of the excess at 97-101
f = ax[1, 2]
V = rf["variants"]
rows = [("all pairs (the record)", V["A"]["groups"]["4+9"]["97-101"], C_ALL),
        ("both muons with a global track", V["G"]["groups"]["4+9"]["97-101"], C_KER),
        ("... and |dxy| < 0.05 cm  (P)", V["P"]["groups"]["4+9"]["97-101"], C_KER),
        ("P, top-like pairs subtracted", V["P-top"]["groups"]["4+9"]["97-101"], C_KER),
        ("P, missing pT < 40 GeV", V["PM"]["groups"]["4+9"]["97-101"], C_KER),
        ("both muons tight (TauPlusX)", rf["tau"]["T"]["groups"]["4+9"]["97-101"], C_TIGHT),
        ("non-tight class: data minus simulation's", {"excess_pairs": tg["regions"]["97-101"]["difference"], "excess_err": tg["regions"]["97-101"]["difference_err"]}, C_SIM)]
yy = np.arange(len(rows))[::-1]
for y, (name, q, col) in zip(yy, rows):
    f.barh(y, q["excess_pairs"], xerr=q["excess_err"], color=col, height=0.55, error_kw={"ecolor": INK, "elinewidth": 1.0})
    f.text(max(q["excess_pairs"], 0) + q["excess_err"] + 60, y, "%+.0f +- %.0f" % (q["excess_pairs"], q["excess_err"]), va="center", fontsize=8, color=INK)
w = t["97-101"]
f.axvline(0.0, color=MUTED, lw=0.8)
f.set_yticks(yy)
f.set_yticklabels([r[0] for r in rows], fontsize=8)
f.set_xlim(-900, 3300)
f.set_xlabel("pairs above the model at 97-101 GeV, cells 4 + 9")
f.set_title("(f) Where the excess goes")
f.grid(axis="x", color=GRID, lw=0.6)

fig.suptitle("The Z's excess at 97-101 GeV taken apart  (probe; one implementation; CMS 2012 open data, cells 4 + 9: mean |eta| < 1.2, mean pT >= 40 GeV)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
p = os.path.join(OUT, "z_wing_taken_apart.png")
fig.savefig(p, dpi=140)
print(p)
