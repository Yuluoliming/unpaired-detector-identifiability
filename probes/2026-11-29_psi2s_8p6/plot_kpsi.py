# -*- coding: utf-8 -*-
"""figure for probes/2026-11-29_psi2s_8p6: the model side of 8.6 against the data."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_psi2s_8p6")
sys.stdout.reconfigure(encoding="utf-8")
o = json.load(open(os.path.join(HERE, "kpsi.json")))
cells = sorted(o["cells"], key=int)
d = o["cells"]
fig = plt.figure(figsize=(19.2, 6.0), dpi=140)
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], left=0.055, right=0.985, top=0.86, bottom=0.16, wspace=0.28)
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(cells))
dm = np.array([d[c]["d_mean_MeV"] for c in cells])
se = np.array([d[c]["data_se_mean"] for c in cells]) * 1e3
pm = np.array([d[c]["model_sd_mean_post"] for c in cells]) * 1e3
err = np.hypot(se, pm)
ax.errorbar(x, dm, yerr=err, fmt="o", ms=7, color="#3B82F6", ecolor="#94A3B8", capsize=3, lw=1.6)
ax.axhline(0.0, color="#1F2937", lw=1.0)
for i, c in enumerate(cells):
    ax.annotate("%+.1f" % dm[i], (x[i], dm[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(cells, fontsize=9)
ax.set_xlabel("cell"); ax.set_ylabel("model minus data window mean [MeV]")
ax.set_title("(a) the mean agrees to a few MeV; the largest is cell 18", fontsize=10)
ax.grid(alpha=0.25)
ax2 = fig.add_subplot(gs[0, 1])
ratio = np.array([d[c]["model_var"] / d[c]["data_var"] for c in cells])
pv = np.array([d[c]["pull_var"] for c in cells])
cols = ["#EF4444" if abs(p) > 1.5 else "#3B82F6" for p in pv]
ax2.bar(x, ratio - 1.0, bottom=1.0, color=cols, width=0.62)
ax2.axhline(1.0, color="#1F2937", lw=1.0)
for i, c in enumerate(cells):
    ax2.annotate("%.2f" % ratio[i], (x[i], ratio[i]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8)
ax2.set_xticks(x); ax2.set_xticklabels(cells, fontsize=9)
ax2.set_ylim(0.80, 1.22)
ax2.set_xlabel("cell"); ax2.set_ylabel("model variance / data variance")
ax2.set_title("(b) the model is 2 to 14 per cent wider, except cell 18", fontsize=10)
ax2.grid(alpha=0.25, axis="y")
ax3 = fig.add_subplot(gs[0, 2])
ax3.bar(x - 0.19, [d[c]["pull_mean"] for c in cells], width=0.36, color="#3B82F6", label="mean")
ax3.bar(x + 0.19, pv, width=0.36, color="#8B5CF6", label="variance")
ax3.axhline(0.0, color="#1F2937", lw=1.0)
ax3.axhline(1.0, color="#94A3B8", ls=":", lw=1.0); ax3.axhline(-1.0, color="#94A3B8", ls=":", lw=1.0)
ax3.set_xticks(x); ax3.set_xticklabels(cells, fontsize=9)
ax3.set_xlabel("cell"); ax3.set_ylabel("pull of the 8.6 statistic")
ax3.set_title("(c) the variance side sits high: combined chi2 %.1f / %d" % (o["combined"]["chi2"], o["combined"]["ndf"]), fontsize=10)
ax3.legend(fontsize=8, loc="lower left")
ax3.grid(alpha=0.25, axis="y")
fig.suptitle("The psi(2S) model side of 8.6: means agree, the variance sits 2 to 14 per cent high", fontsize=13)
os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "psi2s_model.png")
fig.savefig(p)
print("wrote", p, os.path.getsize(p))
