# -*- coding: utf-8 -*-
"""Figure for kcompare4.py: data signal variance over model variance in the window, old divisor and new."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
D = json.load(open(os.path.join(HERE, "kbackend_bg_subtracted_v2.json"), encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
for ax, res, title in ((axes[0], "Z", "Z window"), (axes[1], "J", r"J/$\psi$ window")):
    cells = [c for c in sorted(D[res], key=int)]
    x = np.arange(len(cells))
    new = np.array([D[res][c]["ratio"] for c in cells])
    err = np.array([D[res][c]["ratio_err"] for c in cells])
    old = np.array([D[res][c]["ratio_kcompare3"] for c in cells])
    fw = np.array([D[res][c]["window_share_fw"] for c in cells])
    neg = np.array([D[res][c]["B_is_negative"] for c in cells])
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.plot(x, old, "s", mfc="none", color="tab:gray", label="divided by the full-range yield $N_m$ (kcompare3)")
    if np.all(np.isfinite(err)):
        ax.errorbar(x, new, yerr=err, fmt="o", color="tab:blue", capsize=3, label="divided by the window signal $n-B$")
    else:
        ax.plot(x, new, "o", color="tab:blue", label="divided by the window signal $n-B$ (no error bar yet)")
    ax.plot(x[neg], new[neg], "o", mfc="white", color="tab:blue")
    for xi, f in zip(x, fw):
        ax.annotate("%.3f" % f, (xi, ax.get_ylim()[0]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7, color="0.35")
    ax.set_xticks(x)
    ax.set_xticklabels(cells)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.30 * (hi - lo))
    ax.set_xlabel("cell (grey: model window share $f_w$; open blue: $B<0$)")
    ax.set_ylabel("data signal variance / model variance at $\\theta=0$")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
out = os.path.join(FIG, "signal_variance_ratio.png")
fig.savefig(out, dpi=200)
print("wrote", out)
