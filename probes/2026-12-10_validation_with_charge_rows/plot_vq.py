# -*- coding: utf-8 -*-
"""Figure of the validation sandbox with the charge rows in the solve (vq_worlds<TAG>.json), beside the sandbox of
2026-12-09 without them (vp_worlds<TAG>.json).  PROBE, sandbox seeds.   usage: python -B plot_vq.py [_smoke]"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
FIG = os.path.join(ROOT, "figures", "2026-12-10_validation_with_charge_rows")
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.load(open(os.path.join(HERE, "vq_worlds%s.json" % TAG), encoding="utf-8"))
opath = os.path.join(PROBES, "2026-12-09_field_validation_sandbox", "vp_worlds%s.json" % TAG)
OLD = json.load(open(opath, encoding="utf-8"))["worlds"] if os.path.exists(opath) else {}
W = R["worlds"]
NOISY = [w for w in ("empty", "M", "inj1") if w in W and W[w]["replicas"]]
NAME = {"empty": "empty world", "M": "world M", "inj1": "injection"}
GROUPS = ["scale", "K", "L", "E", "O"]
NREAD = {"scale": 8, "K": 8, "L": 8, "E": 96, "O": 96}
INK, MUTED, BLUE, GREY, RED = "#222222", "#777777", "#0072B2", "#9A9A9A", "#B2182B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})

fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.9), gridspec_kw={"width_ratios": [1.55, 0.8, 1.0, 1.0]})
a1, a2, a3, a4 = axes

# (a) pull r.m.s. by group and world
x0 = 0
ticks, labels = [], []
for wi, w in enumerate(NOISY):
    ncopy = len(W[w]["replicas"])
    for gi, g in enumerate(GROUPS):
        x = x0 + gi
        se = 1.0 / np.sqrt(2.0 * NREAD[g] * ncopy)                             # sampling error of an r.m.s. of independent unit pulls
        a1.plot([x, x], [1 - 2 * se, 1 + 2 * se], color="#DDDDDD", lw=6, solid_capstyle="butt", zorder=1)
        if w in OLD and OLD[w].get("pull_rms"):
            a1.plot(x - 0.16, OLD[w]["pull_rms"][g], marker="o", ms=6.5, mfc="white", mec=GREY, mew=1.5, ls="none", zorder=3,
                    label="without charge rows (sandbox of 2026-12-09)" if (wi == 0 and gi == 0) else None)
        a1.plot(x + 0.16, W[w]["pull_rms"][g], marker="o", ms=6.5, mfc=BLUE, mec="white", mew=1.0, ls="none", zorder=4,
                label=("with the %d charge rows" % R["rows"]["charge"]) if (wi == 0 and gi == 0) else None)
        ticks.append(x)
        labels.append(g)
    a1.text(x0 + 2, 1.49, "%s\nall 216: %.3f" % (NAME[w], W[w]["pull_rms"]["all_216"]), ha="center", va="top", fontsize=9, color=INK)
    x0 += len(GROUPS) + 1
a1.axhline(1.0, color="#888888", lw=0.8)
a1.plot([], [], color="#DDDDDD", lw=6, label="1 +- 2 sampling errors (independent pulls)")
a1.set_xticks(ticks)
a1.set_xticklabels(labels, fontsize=9)
a1.set_ylim(0.45, 1.50)
a1.set_ylabel("r.m.s. of the pulls over readings and copies")
a1.legend(loc="lower left", frameon=False, fontsize=8.5, ncol=1)
a1.set_title("(a) pull width by group of readings", fontsize=10.5, loc="left")

# (b) e
xs = np.arange(len(NOISY))
a2.axhspan(208 - 20.4, 208 + 20.4, color="#EEEEEE", zorder=0)
a2.axhline(208, color="#AAAAAA", lw=0.8, zorder=1)
a2.axhline(311.19, color=RED, lw=1.2, ls="--")
a2.text(len(NOISY) - 0.55, 311.19, "line 311.2", color=RED, fontsize=8.5, va="bottom", ha="right")
a2.text(len(NOISY) - 0.55, 208 + 20.4, "chi2(208): 208 +- 20.4", color=MUTED, fontsize=8, va="bottom", ha="right")
for i, w in enumerate(NOISY):
    if w in OLD and OLD[w].get("e"):
        a2.plot(i - 0.14, OLD[w]["e"]["value"], marker="o", ms=7, mfc="white", mec=GREY, mew=1.5, ls="none")
    a2.plot(i + 0.14, W[w]["e"]["value"], marker="o", ms=7, mfc=BLUE, mec="white", mew=1.0, ls="none")
    a2.annotate("%.0f" % W[w]["e"]["value"], (i + 0.14, W[w]["e"]["value"]), textcoords="offset points", xytext=(7, 0), fontsize=8.5, va="center", color=INK)
a2.set_xticks(xs)
a2.set_xticklabels([NAME[w] for w in NOISY], fontsize=9)
a2.set_xlim(-0.5, len(NOISY) - 0.5)
a2.set_ylim(140, 330)
a2.set_ylabel("e = N pbar^T R^+ pbar")
a2.set_title("(b) the common shift, e", fontsize=10.5, loc="left")

# (c) pull of the common d
a3.axhspan(-1, 1, color="#EEEEEE", zorder=0)
a3.axhline(0, color="#AAAAAA", lw=0.8, zorder=1)
allp = []
for i, w in enumerate(NOISY):
    p = np.array(W[w]["pull_of_the_common_d"])
    allp += list(p)
    a3.plot(i + np.linspace(-0.22, 0.22, p.size), p, marker="o", ms=6, mfc=BLUE, mec="white", mew=0.9, ls="none")
    tr, ce, sp = W[w]["truth"][216], W[w]["centre"][216], W[w]["sd_post"][216]
    a3.text(i, -3.25, "truth %+.2f\ncentre %+.2f\n+- %.2f" % (tr * 1e4, ce * 1e4, sp * 1e4), ha="center", va="bottom", fontsize=8, color=MUTED)
allp = np.array(allp)
a3.set_xticks(xs)
a3.set_xticklabels([NAME[w] for w in NOISY], fontsize=9)
a3.set_xlim(-0.5, len(NOISY) - 0.5)
a3.set_ylim(-3.3, 3.3)
a3.set_ylabel("pull of the common d (not a test of its own)")
a3.set_title("(c) the common d: r.m.s. %.2f over %d copies\n(grey text: in units of 1e-4)" % (float(np.sqrt(np.mean(allp ** 2))), allp.size), fontsize=10.5, loc="left")

# (d) the charge rows' chi2 in the copies
a4.axhspan(109.3 - 14.8, 109.3 + 14.8, color="#EEEEEE", zorder=0)
a4.axhline(109.3, color="#AAAAAA", lw=0.8, zorder=1)
a4.axhline(153.6, color=RED, lw=1.2, ls="--")
a4.text(len(NOISY) - 0.55, 153.6, "alarm line of 12-09: 153.6", color=RED, fontsize=8.5, va="bottom", ha="right")
a4.text(-0.45, 64.0, "grey band: the null of 2026-12-09, 109.3 +- 14.8", color=MUTED, fontsize=8, va="bottom", ha="left")
allc = []
for i, w in enumerate(NOISY):
    c = np.array(W[w]["charge_rows_chi2_minus_noise_free"])
    allc += list(c)
    a4.plot(i + np.linspace(-0.22, 0.22, c.size), c, marker="o", ms=6, mfc=BLUE, mec="white", mew=0.9, ls="none")
allc = np.array(allc)
a4.set_xticks(xs)
a4.set_xticklabels([NAME[w] for w in NOISY], fontsize=9)
a4.set_xlim(-0.5, len(NOISY) - 0.5)
a4.set_ylim(60, 170)
a4.set_ylabel("chi2 of the charge rows: copy minus noise-free")
a4.set_title("(d) %d charge rows, the alarm's null:\n%.1f +- %.1f over %d copies" % (R["rows"]["charge"], allc.mean(), allc.std(ddof=1) if allc.size > 1 else float("nan"), allc.size), fontsize=10.5, loc="left")

fig.suptitle("Validation worlds with the charge rows in the solve (probe, sandbox seeds%s): %d copies per world; pull = (estimate - expected centre) / scatter of the recovered value"
             % ("; SMOKE, small pools" if R.get("smoke") else "", R["nrep"]), fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
os.makedirs(FIG, exist_ok=True)
out = os.path.join(FIG, "validation_with_charge_rows%s.png" % TAG)
fig.savefig(out, dpi=130)
print("figure written:", out)
