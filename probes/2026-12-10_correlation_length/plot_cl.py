# -*- coding: utf-8 -*-
"""Figure of the held-out choice of the correlation length (cl_select<TAG>.json) and, when it exists, of the closed-world
check with the charge rows (cl_charge<TAG>.json).  PROBE.   usage: python -B plot_cl.py [_smoke]"""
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
FIG = os.path.join(ROOT, "figures", "2026-12-10_correlation_length")
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.load(open(os.path.join(HERE, "cl_select%s.json" % TAG), encoding="utf-8"))
cpath = os.path.join(HERE, "cl_charge%s.json" % TAG)
C = json.load(open(cpath, encoding="utf-8")) if os.path.exists(cpath) else None
INK, MUTED, BLUE, RED = "#222222", "#777777", "#0072B2", "#B2182B"
COL = ["#0072B2", "#56B4E9", "#009E73", "#D55E00", "#E69F00", "#CC79A7"]
CLASSES = ["Z phi rows", "Z group means", "Z group variances", "J/psi phi rows", "J/psi group means", "J/psi group variances"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})

keys = sorted(R["scan"], key=lambda k: -R["scan"][k]["ell"])
ell = np.array([R["scan"][k]["ell"] for k in keys])
tot = np.array([R["scan"][k]["sum"] for k in keys])
byc = np.array([R["scan"][k]["by_class"] for k in keys])                      # (ells, 6)
dof = np.array(R["scan"][keys[0]]["dof_by_class"])
rots = sorted(R["scan"][keys[0]]["rotations"])
per_rot = np.array([[R["scan"][k]["rotations"][r]["held_out_sum"] for r in rots] for k in keys])
best = int(np.argmin(tot))

fig, axes = plt.subplots(1, 3 if C else 2, figsize=(16.5 if C else 11.5, 4.9))
a1, a2 = axes[0], axes[1]
if np.all(np.isfinite(per_rot)):
    for j, r in enumerate(rots):
        a1.plot(ell, per_rot[:, j] - per_rot[:, j].min(), color="#BBBBBB", lw=1.0, marker="o", ms=3, label="one rotation, minus its own minimum" if j == 0 else None)
a1.plot(ell, tot - tot.min(), color=BLUE, lw=2.2, marker="o", ms=6, mec="white", mew=1.0, label="sum over the %d rotations and the six row classes" % len(rots))
a1.annotate("chosen: %.4g\n(sum %.1f)" % (ell[best], tot[best]), (ell[best], 0.0), textcoords="offset points", xytext=(0, 22), ha="center", fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
a1.axvline(0.25, color=MUTED, lw=0.9, ls=":")
a1.text(0.25, a1.get_ylim()[1], " in use since 2026-12-03: 0.25", fontsize=8.5, color=MUTED, va="top", ha="left")
a1.set_xscale("log")
a1.set_xticks(ell)
a1.set_xticklabels(["%.3g" % v for v in ell])
a1.minorticks_off()
a1.set_xlabel("correlation length of the smoothness prior")
a1.set_ylabel("held-out chi2 minus its minimum")
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper center", frameon=False, fontsize=8.5)
a1.set_title("(a) held-out data rows against model pairs not used in training", fontsize=10.5, loc="left")

for c in range(6):
    y = byc[:, c] - byc[:, c].min()
    a2.plot(ell, y, color=COL[c], lw=1.5, marker="o", ms=4.5, mec="white", mew=0.8,
            label="%s: smallest at %.3g, %.2f per row there" % (CLASSES[c], ell[int(np.argmin(byc[:, c]))], byc[int(np.argmin(byc[:, c])), c] / dof[c]))
a2.legend(loc="upper center", frameon=False, fontsize=8.5)
a2.set_xscale("log")
a2.set_xlim(ell.max() * 1.15, ell.min() * 0.87)
a2.set_xticks(ell)
a2.set_xticklabels(["%.3g" % v for v in ell])
a2.minorticks_off()
a2.set_xlabel("correlation length (long on the left)")
a2.set_ylabel("held-out chi2 of the class minus its own minimum")
a2.grid(axis="y", color="#E6E6E6", lw=0.8)
a2.set_title("(b) the same, by row class", fontsize=10.5, loc="left")
a1.set_xlim(ell.max() * 1.15, ell.min() * 0.87)

if C:
    a3 = axes[2]
    for j, (cname, S) in enumerate(C["scan"].items()):
        ks = sorted((k for k in S if k != "choice"), key=lambda q: -float(q))
        x = np.array([float(k) for k in ks])
        w = np.array([S[k]["sum_without"] for k in ks])
        d = np.array([S[k]["with_minus_without"] for k in ks])
        a3.plot(x, w - w.min(), color=COL[j], lw=1.6, marker="o", ms=5, mec="white", mew=0.9, label="%s: held-out chi2 without charge rows, minus its minimum" % cname)
        a3.plot(x, d, color=COL[j], lw=1.2, ls="--", marker="s", ms=4, mec="white", mew=0.8, label="%s: with minus without charge rows" % cname)
    a3.axhline(0.0, color="#888888", lw=0.8)
    a3.set_xscale("log")
    a3.set_xlim(max(x) * 1.15, min(x) * 0.87)
    a3.set_xticks(x)
    a3.set_xticklabels(["%.3g" % v for v in x])
    a3.minorticks_off()
    a3.set_xlabel("correlation length")
    a3.set_ylabel("chi2 of an independent noisy copy of the mass rows")
    a3.grid(axis="y", color="#E6E6E6", lw=0.8)
    a3.legend(loc="upper center", frameon=False, fontsize=8)
    a3.set_title("(c) closed world, two copies: charge rows in the training\nshift the curve by 0.3 to 5.3; its steps by at most 0.64", fontsize=10.5, loc="left")
fig.suptitle("Correlation length of the smoothness prior, chosen on held-out data rows of the final mass-row configuration (probe%s; data readings are not results)\n"
             "ten folds of the data, two held out, five rotations; training on one half of the model pairs, scoring against the other half; "
             "window 2 sigma68, same-sign factor 1.75" % ("; SMOKE, small pools" if R.get("smoke") else ""), fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.91))
os.makedirs(FIG, exist_ok=True)
out = os.path.join(FIG, "correlation_length%s.png" % TAG)
fig.savefig(out, dpi=130)
print("figure written:", out)
