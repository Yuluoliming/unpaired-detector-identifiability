# -*- coding: utf-8 -*-
"""Figure of the validation-worlds sandbox (reads vp_worlds.json only).  Label: probe; sandbox seeds, not results."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "figures", "2026-12-09_field_validation_sandbox")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(HERE, "vp_worlds.json"), encoding="utf-8"))
G, W, T = R["groups"], R["worlds"], R["tests"]
C = ["#0072B2", "#D55E00", "#009E73"]          # blue, vermillion, green (checked with the dataviz validator, light mode)
MK = ["o", "s", "^"]
INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#e3e5e8"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})
ETA = ["%.1f" % (-2.1 + 0.6 * i) for i in range(8)]
fig, ax = plt.subplots(2, 3, figsize=(16.5, 9.2))

# (a) world M: centre - truth against the linear prior term, 24 eta readings
a = ax[0, 0]
c = np.array(W["M"]["centre_minus_truth_in_post"])[:24]
l = np.array(W["M"]["linear_prior_term_in_post"])[:24]
x = np.arange(24) + np.repeat([0, 1, 2], 8)
a.axhline(0, color=MUTED, lw=0.8)
a.plot(x, l, ls="none", marker="_", ms=13, mew=2, color=C[1], label="prior alone predicts ( $-H^{-1}Px_{truth}$ )")
a.plot(x, c, ls="none", marker="o", ms=5.5, color=C[0], label="centre $-$ truth, noise-free rows")
for g, name in enumerate(("scale", "K (stretch)", "L (energy loss)")):
    a.text(x[8 * g] - 0.3, 2.02, name, color=INK, fontsize=9.5, va="top")
a.annotate("outermost $\\eta$ bins of K:\nnot the prior", xy=(x[15], c[15]), xytext=(x[10] + 0.2, 1.50), color=INK, fontsize=9,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.set_xticks(x)
a.set_xticklabels(ETA * 3, rotation=90, fontsize=7.5)
a.set_ylim(-0.35, 2.1)
a.set_xlabel("$\\eta$ bin centre")
a.set_ylabel("posterior errors")
a.set_title("(a) World M: the offset of the centre is the prior's,\n      except K at the edges")
a.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=8.5)
a.grid(axis="y", color=GRID, lw=0.6)

# (b) injection: recovered / injected
a = ax[0, 1]
xe = np.arange(8)
a.axhspan(0.85, 1.05, color=GRID, alpha=0.7, lw=0)
a.axhline(1, color=MUTED, lw=0.8)
for i, (k, lab) in enumerate((("scale_ratio", "scale ($\\pm3$ posterior errors per bin)"), ("K_ratio", "K ($\\pm3$ posterior errors per bin)"),
                              ("O_harmonic_ratio", "O first harmonic ($10^{-3}\\cos\\phi$)"))):
    a.plot(xe + 0.12 * (i - 1), T["PV4"][k], ls="none", marker=MK[i], ms=6, color=C[i], label=lab)
a.set_xticks(xe)
a.set_xticklabels(ETA)
a.set_ylim(0.8, 1.1)
a.set_xlabel("$\\eta$ bin centre")
a.set_ylabel("recovered / injected  (expected centres)")
a.set_title("(b) Injected changes come back\n      (band: the range written before the run)")
a.legend(loc="lower center", fontsize=8.5)
a.grid(axis="y", color=GRID, lw=0.6)

# (c) pull widths per group and world
a = ax[0, 2]
names = list(G.keys())
a.axhspan(0.85, 1.15, color=GRID, alpha=0.7, lw=0)
a.axhline(1, color=MUTED, lw=0.8)
for i, w in enumerate(("empty", "M", "inj1")):
    y = [W[w]["pull_rms"][g] for g in names]
    a.plot(np.arange(5) + 0.14 * (i - 1), y, ls="none", marker=MK[i], ms=6.5, color=C[i],
           label={"empty": "empty world", "M": "world M (simulated map + family layer)", "inj1": "injection at the data's solution"}[w])
a.text(2.07, W["empty"]["pull_rms"]["L"] + 0.012, "1.156", color=INK, fontsize=8.5)
a.set_xticks(np.arange(5))
a.set_xticklabels(["scale (8)", "K (8)", "L (8)", "E cells (96)", "O cells (96)"])
a.set_ylim(0.75, 1.25)
a.set_ylabel("r.m.s. of the pulls, 8 noisy copies")
a.set_title("(c) Pull widths, with the spread of recovered\n      values as the unit (band 0.85 to 1.15)")
a.legend(loc="lower left", fontsize=8.5)
a.grid(axis="y", color=GRID, lw=0.6)

# (d) e against chi2 of the rank
a = ax[1, 0]
rank = W["empty"]["e"]["rank"]
xx = np.linspace(130, 330, 400)
a.plot(xx, stats.chi2.pdf(xx, rank), color=MUTED, lw=1.4)
a.fill_between(xx, 0, stats.chi2.pdf(xx, rank), color=GRID, alpha=0.7, lw=0)
q1, q2 = stats.chi2.ppf(0.997, rank), stats.chi2.ppf(1 - (1 - 0.997 ** (1.0 / 654)), rank)
a.axvline(q1, color=INK, lw=0.9, ls=(0, (4, 3)))
a.text(q1 + 1.5, 0.0185, "99.7 %% for one test\n%.0f" % q1, color=INK, fontsize=8.5, va="top")
a.axvline(q2, color=INK, lw=0.9)
a.text(q2 + 1.5, 0.0125, "99.7 %% jointly for\n654 tests: %.0f" % q2, color=INK, fontsize=8.5, va="top")
for i, w in enumerate(("empty", "M", "inj1")):
    e = W[w]["e"]["value"]
    a.plot([e], [stats.chi2.pdf(e, rank)], ls="none", marker=MK[i], ms=8, color=C[i])
    if w == "M":
        a.annotate("world M  %.0f" % e, xy=(e, stats.chi2.pdf(e, rank)), xytext=(e + 5, stats.chi2.pdf(e, rank) + 0.0012), color=INK, fontsize=9)
    elif w == "empty":
        a.annotate("empty %.0f, injection %.0f" % (e, W["inj1"]["e"]["value"]), xy=(e, stats.chi2.pdf(e, rank)),
                   xytext=(133, 0.0125), color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.set_xlim(130, 330)
a.set_ylim(0, 0.0215)
a.set_xlabel("e = N $\\bar p^{T} R^{+} \\bar p$   (R from theory, rank %d)" % rank)
a.set_ylabel("$\\chi^2_{%d}$ density" % rank)
a.set_title("(d) Mean pulls of all 216 readings together")
a.grid(axis="y", color=GRID, lw=0.6)

# (e) nonlinear minus linear, by group
a = ax[1, 1]
a.axhline(0.2, color=INK, lw=0.9, ls=(0, (4, 3)))
a.text(4.45, 0.207, "0.2 (predicted limit)", color=INK, fontsize=8.5, ha="right")
for i, w in enumerate(("empty", "M", "inj1")):
    NL = np.abs(np.array([r["nonlinear_minus_linear"] for r in W[w]["replicas"]]))
    mx = [NL[:, G[g][0]:G[g][1]].max() for g in names]
    md = [np.median(NL[:, G[g][0]:G[g][1]]) for g in names]
    a.plot(np.arange(5) + 0.14 * (i - 1), mx, ls="none", marker=MK[i], ms=6.5, color=C[i],
           label={"empty": "empty", "M": "world M", "inj1": "injection"}[w] + ": largest")
    a.plot(np.arange(5) + 0.14 * (i - 1), md, ls="none", marker=MK[i], ms=6.5, mfc="white", color=C[i])
a.plot([], [], ls="none", marker="o", ms=6.5, mfc="white", color=MUTED, label="open symbols: median")
a.set_xticks(np.arange(5))
a.set_xticklabels(["scale", "K", "L", "E cells", "O cells"])
a.set_ylim(0, 0.5)
a.set_ylabel("|full solve $-$ linear prediction| / spread")
a.set_title("(e) Where a noisy copy departs from the linear\n      prediction: the resolution stretch K")
a.legend(loc="upper right", fontsize=8.5)
a.grid(axis="y", color=GRID, lw=0.6)

# (f) the out-of-family tail: bias against what the rows see
a = ax[1, 2]
ct = np.array(W["tail"]["centre_minus_truth_in_post"])
a.axhline(0, color=MUTED, lw=0.8)
for i, (lab, sl) in enumerate((("scale", slice(0, 8)), ("K", slice(8, 16)), ("L", slice(16, 24)))):
    a.plot(xe + 0.14 * (i - 1), ct[sl], ls="none", marker=MK[i], ms=6.5, color=C[i], label=lab)
cm, ctl = W["M"]["chi2_noise_free"], W["tail"]["chi2_noise_free"]
added = sum(ctl[0]) + sum(ctl[1]) - sum(cm[0]) - sum(cm[1])
nrows = R["rows"][0][0] + R["rows"][1][0] + 2 * (330 + 60)
a.text(0.02, 0.03, "$\\chi^2$ added by the tail (noise-free): %.0f\nnoise s.d. of the $\\chi^2$ of the %d rows: %.0f"
       % (added, nrows, np.sqrt(2 * nrows)), transform=a.transAxes, color=INK, fontsize=9, va="bottom")
a.set_xticks(xe)
a.set_xticklabels(ETA)
a.set_ylim(-11.5, 7.5)
a.set_xlabel("$\\eta$ bin centre")
a.set_ylabel("centre $-$ truth  (posterior errors)")
a.set_title("(f) A low-mass tail on the J/$\\psi$ only: readings move\n      by up to 5.7 errors, the rows do not notice")
a.legend(loc="upper right", ncol=3, fontsize=8.5)
a.grid(axis="y", color=GRID, lw=0.6)

fig.suptitle("Validation worlds of the fine-grid field configuration, sandbox at full size (probe; sandbox seeds; 8 copies per world)",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.965))
p = os.path.join(OUT, "validation_worlds.png")
fig.savefig(p, dpi=140)
print("wrote", os.path.abspath(p), "; chi2 added by the tail", round(added, 1), "; rows", nrows)
