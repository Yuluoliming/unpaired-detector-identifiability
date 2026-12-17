# -*- coding: utf-8 -*-
"""Figure of the proposed prior of the phi-average of O against the present one, and of the variant "_x2".
Inputs: dp_prior.json, dp_run.json and, when present, dp_prior_x2.json, dp_run_x2.json.
PROBE, closed worlds; nothing here is a result.   usage: python -B plot_dp.py [_smoke]
-> figures/2026-12-10_common_d_prior/common_d_prior<TAG>.png"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
PR, R = load("dp_prior.json"), load("dp_run%s.json" % TAG)
HAVE2 = (not TAG) and os.path.exists(os.path.join(HERE, "dp_run_x2.json"))
PR2, R2 = (load("dp_prior_x2.json"), load("dp_run_x2.json")) if HAVE2 else (None, None)
W = R["worlds"]
INK, MUTED, OLD, NEW, VAR, RED = "#222222", "#777777", "#9A9A9A", "#0072B2", "#D55E00", "#B2182B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17.5, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
ETA = ["-2.4\n-1.8", "-1.8\n-1.2", "-1.2\n-0.6", "-0.6\n0", "0\n0.6", "0.6\n1.2", "1.2\n1.8", "1.8\n2.4"]
x = np.arange(8)
sets = [("present (the one of version 1)", OLD, PR, R, "base", "present"), ("proposal: 2e-3 / 2e-2 per eta bin", NEW, PR, R, "new", "proposed")]
if HAVE2:
    sets.append(("variant: 4e-3 / 4e-2 per eta bin", VAR, PR2, R2, "new", "proposed"))

# (a) prior and posterior sd of the phi-average of O per eta bin
ref = "Q1" if "Q1" in W else list(W)[0]
for lab, col, pr, rr, kp, kr in sets:
    sd = np.array([pr["prior_sd"]["phi-mean of O %d" % b][kp] for b in range(8)])
    po = np.array(rr["worlds"][ref]["with"]["posterior_error_d_per_eta_bin"][kr])
    a1.plot(x, 1e4 * sd, color=col, lw=1.3, ls="--", marker="s", ms=4.5, mec="white")
    a1.plot(x, 1e4 * po, color=col, lw=2.0, marker="o", ms=6, mec="white", label=lab)
a1.plot([], [], color=MUTED, lw=1.3, ls="--", marker="s", ms=4.5, mec="white", label="dashed: prior sd of the bin")
a1.plot([], [], color=MUTED, lw=2.0, marker="o", ms=6, mec="white", label="solid: posterior error with the charge rows")
a1.set_yscale("log")
a1.set_xticks(x)
a1.set_xticklabels(ETA, fontsize=8.5)
a1.set_xlabel("eta bin")
a1.set_ylabel("sd of the phi-average of O in the bin  [1e-4]")
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper center", frameon=False, fontsize=8.3, ncol=1)
a1.set_ylim(0.6, 6000)
a1.set_title("(a) the d of each eta bin: prior and posterior", fontsize=10.5, loc="left")

# (b) the common d in the worlds
worlds = [(nm, txt) for nm, txt in (("Q1", "common d of 1e-3\ninjected"), ("Q2", "+1e-3 inside,\n-1e-3 outside"), ("Q3", "efficiency slope\n0.63 GeV (fake d)")) if nm in W]
rows = [(nm, txt, lab, t2) for nm, txt in worlds for lab, t2 in (("without", "mass rows only"), ("with", "with charge rows"))]
y = np.arange(len(rows))[::-1].astype(float)
off = np.linspace(0.22, -0.22, len(sets))
for (lab, col, pr, rr, kp, kr), o in zip(sets, off):
    v = np.array([rr["worlds"][nm][wl]["common_d"][kr] for nm, _, wl, _ in rows])
    e = np.array([rr["worlds"][nm][wl]["posterior_error_common_d"][kr] for nm, _, wl, _ in rows])
    a2.errorbar(1e4 * v, y + o, xerr=1e4 * e, fmt="o", color=col, ms=5.5, mec="white", capsize=2.5, lw=1.3, label=lab.split(":")[0].split(" (")[0])
for yy, (nm, _, _, _) in zip(y, rows):
    t = W[nm]["truth_common_d"]
    a2.plot([1e4 * t, 1e4 * t], [yy - 0.4, yy + 0.4], color=RED, lw=1.4)
a2.plot([], [], color=RED, lw=1.4, label="truth")
a2.set_yticks(y)
a2.set_yticklabels(["%s\n%s" % (txt, t2) for _, txt, _, t2 in rows], fontsize=8.0)
a2.set_xlabel("common d at the noise-free centre, +- posterior error  [1e-4]")
a2.grid(axis="x", color="#E6E6E6", lw=0.8)
a2.legend(loc="lower left", frameon=False, fontsize=8.3)
a2.set_title("(b) the common d in three closed worlds", fontsize=10.5, loc="left")

# (c) the numbers that decide
tab = []
if "Q1" in W:
    tab.append(("injected 1e-3 recovered,\nwith the charge rows", [rr["worlds"]["Q1"]["with"]["common_d"][kr] / 1e-3 for _, _, _, rr, _, kr in sets], "%.3f"))
    tab.append(("the same, mass rows only", [rr["worlds"]["Q1"]["without"]["common_d"][kr] / 1e-3 for _, _, _, rr, _, kr in sets], "%.3f"))
    tab.append(("posterior error of the\ncommon d  [1e-4]", [1e4 * rr["worlds"]["Q1"]["with"]["posterior_error_common_d"][kr] for _, _, _, rr, _, kr in sets], "%.3f"))
cw = [pr["width_of_a_constant_common_to_all_of_O"][kp] for _, _, pr, _, kp, _ in sets]
tab.append(("prior width of a constant\ncommon to all eta  [1e-4]", [1e4 * c for c in cw], "%.2f"))
if "Q1" in W:
    last = sets[-1]
    v = last[3]["worlds"]["Q1"]
    k = last[5]
    cr = 1.0 / np.sqrt(1.0 / v["with"]["posterior_error_common_d"][k] ** 2 - 1.0 / v["without"]["posterior_error_common_d"][k] ** 2)
    tab.append(("... / precision of the\ncharge rows (%.2fe-4)" % (1e4 * cr), [c / cr for c in cw], "%.1f"))
if "Q3" in W:
    tab.append(("fake common d of the\nslope  [1e-4]", [1e4 * rr["worlds"]["Q3"]["with"]["common_d"][kr] for _, _, _, rr, _, kr in sets], "%.2f"))
    tab.append(("largest move of scale, K, L\n[present post. errors]", [0.0] + [max(rr["worlds"][nm]["with"]["largest_difference_of_scale_K_L_in_present_posterior_errors"] for nm in rr["worlds"])
                                                                               for _, _, _, rr, _, _ in sets[1:]], "%.3f"))
a3.axis("off")
a3.set_title("(c) what changes", fontsize=10.5, loc="left")
xs = np.linspace(0.58, 0.95, len(sets))
for xx, (lab, col, *_r) in zip(xs, sets):
    a3.text(xx, 0.95, lab.split(":")[0].split(" (")[0], color=col, fontsize=9.5, ha="center", transform=a3.transAxes)
for i, (name, vals, f) in enumerate(tab):
    yy = 0.85 - 0.118 * i
    a3.text(0.0, yy, name, fontsize=8.8, va="center", transform=a3.transAxes, color=INK)
    for xx, v, (lab, col, *_r) in zip(xs, vals, sets):
        a3.text(xx, yy, f % v, fontsize=11.5, va="center", ha="center", transform=a3.transAxes, color=col)
a3.text(0.0, 0.0, "rule of 2026-11-22: a prior not narrower than 10 times the data's precision", fontsize=8.5, color=MUTED, transform=a3.transAxes)
fig.suptitle("A prior of its own for the phi-average of O (a proposal, not adopted): closed worlds with the 116 charge rows, noise-free centres (probe%s; nothing here is a result)"
             % ("; SMOKE, small pools" if R.get("smoke") else ""), fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(ROOT, "figures", "2026-12-10_common_d_prior")
os.makedirs(out, exist_ok=True)
out = os.path.join(out, "common_d_prior%s.png" % TAG)
fig.savefig(out, dpi=130)
print("figure written:", out)
