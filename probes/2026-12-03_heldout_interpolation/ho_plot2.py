# -*- coding: utf-8 -*-
"""Figures with the centred fields (probe, sandbox).  Reads ho_fit_results_centred.json and ho_fit_curves_centred.npz.
fig_a_upsilon_v2c.png, fig_b_psi2s_v2c.png : spectra with V0, V1, V2c_joint; fig_c_summary_v2.png : combined delta and s per
resonance (categorical axis), V0, V1, V2c, V2c_joint, per-cell values as faint markers behind each combined point."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402

FIG = os.path.join(H.ROOT, "figures", "2026-12-03_heldout_interpolation")
BG, TXT = "#fcfcfb", "#3a3a3a"
COL = {"V0": "#2a78d6", "V1": "#eb6834", "V2c": "#1baf7a", "V2c_joint": "#8a5cc2"}
LAB = {"V0": "V0 kernel only", "V1": "V1 joint fit", "V2c": "V2c fit + Z-trained centred fields", "V2c_joint": "V2c_joint fit + Z and J/psi centred fields"}
R = json.load(open(os.path.join(HERE, "ho_fit_results_centred.json")))
Cv = np.load(os.path.join(HERE, "ho_fit_curves_centred.npz"))
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.edgecolor": TXT,
                     "figure.facecolor": BG, "axes.facecolor": BG, "font.size": 9})


def spectrum_fig(region, prefix, title, fname, groups, labels):
    ed = H.edges(region)
    ce = 0.5 * (ed[1:] + ed[:-1])
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.05})
    for gi, cells in enumerate(groups):
        a, p = ax[0, gi], ax[1, gi]
        osum = sum(Cv["%s_V1_%d_os" % (prefix, c)] for c in cells)
        a.errorbar(ce, osum, yerr=np.sqrt(np.maximum(osum, 1)), fmt="o", ms=2.5, color=TXT, lw=0.6, label="data (OS)")
        a.plot(ce, sum(Cv["%s_V1_%d_bkg" % (prefix, c)] for c in cells), color="#888888", lw=1.0, ls="--", label="background (V1 fit)")
        for v in ("V0", "V1", "V2c_joint"):
            mu = sum(Cv["%s_%s_%d_mu" % (prefix, v, c)] for c in cells)
            var = sum(Cv["%s_%s_%d_var" % (prefix, v, c)] for c in cells)
            a.plot(ce, mu, color=COL[v], lw=1.2, label=LAB[v])
            p.plot(ce, (osum - mu) / np.sqrt(var), color=COL[v], lw=0.9)
        a.set_title(labels[gi], fontsize=9)
        if gi == 0:
            a.set_ylabel("pairs per %.0f MeV" % (1000 * (ed[1] - ed[0])))
            p.set_ylabel("pull")
            handles, labels_ = a.get_legend_handles_labels()
        p.axhline(0, color=TXT, lw=0.5)
        p.set_ylim(-8, 8)
        p.set_xlabel("m(mu mu) [GeV]")
        a.grid(alpha=0.15)
        p.grid(alpha=0.15)
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.legend(handles, labels_, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.965))
    fig.subplots_adjust(top=0.875)
    fig.text(0.01, 0.005, "probe, sandbox: fixed-template fits (no shift/width freedom); numbers are not results", fontsize=7)
    fig.savefig(os.path.join(FIG, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


GL = ("cells 2,3,7,8 (|eta| < 1.2 rows)", "cells 12,13,17,18 (|eta| > 1.2 rows)")
spectrum_fig("Ups", "Ups_weighted", "Upsilon region (templates pT-reweighted)", "fig_a_upsilon_v2c.png", ((2, 3, 7, 8), (12, 13, 17, 18)), GL)
spectrum_fig("psi2S", "psi2S", "psi(2S) region", "fig_b_psi2s_v2c.png", ((2, 3, 7, 8), (12, 13, 17, 18)), GL)

# ---- summary: slots 0..5
# (Fable, 2026-12-03: the Upsilon lines are ONE common fit, so they get one slot; the held-out columns are shaded.)
slots = [("Jpsi", 0, "J/psi", "used in the fit"), ("psi2S", 1, "psi(2S)", "held out"), ("Ups_weighted", 2, "Upsilon", "held out"),
         ("Z", 3, "Z", "used in the fit")]
ticks = [(0, "J/psi\n3.10 GeV", "used in the fit"), (1, "psi(2S)\n3.69 GeV", "HELD OUT"),
         (2, "Upsilon(1S, 2S, 3S)\n9.46 to 10.36 GeV", "HELD OUT (one common fit)"), (3, "Z\n91.2 GeV", "used in the fit")]
VS = ("V0", "V1", "V2c", "V2c_joint")
off = dict(zip(VS, (-0.27, -0.09, 0.09, 0.27)))
fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"hspace": 0.08})
for ri, (kk, key1, ylab, ref) in enumerate((("combined_delta1e4", "delta1e4", "delta [1e-4]", 0.0), ("combined_s", "s", "width scale s", 1.0))):
    a = ax[ri]
    for v in VS:
        for rkey, x0, _, _ in slots:
            cells = R[rkey]["variants"][v]["cells"]
            excl = set(R[rkey]["excluded_cells"])
            ys = [c[key1] for k, c in cells.items() if k not in excl]
            es = [c["err_" + ("delta1e4" if key1 == "delta1e4" else "s")] for k, c in cells.items() if k not in excl]
            xs = x0 + off[v] + np.linspace(-0.035, 0.035, len(ys))
            a.plot(xs, ys, "o", ms=3.2, color=COL[v], alpha=0.3, zorder=1)
            c = R[rkey]["variants"][v][kk]
            a.errorbar([x0 + off[v]], [c["mean"]], yerr=[c["err"]], fmt="o", ms=7, mfc=COL[v], mec=TXT, mew=0.8, color=COL[v], capsize=3, lw=1.6,
                       label=LAB[v] if rkey == "Jpsi" else None, zorder=3)
    a.axhline(ref, color=TXT, lw=0.6)
    a.set_ylabel("combined " + ylab + "\n(faint: single cells)")
    a.grid(alpha=0.15, axis="y")
    a.axvspan(0.5, 2.5, color="#f1f0ec", zorder=0, lw=0)
    for xx in (0.5, 1.5, 2.5):
        a.axvline(xx, color="#cccccc", lw=0.6)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Predicting resonances the fit did not use: data against prediction, in peak position (top) and width (bottom)", fontsize=10, y=0.985)
fig.subplots_adjust(top=0.875)
ax[1].set_xticks([t[0] for t in ticks])
ax[1].set_xticklabels(["%s\n%s" % (t[1], t[2]) for t in ticks])
ax[1].set_xlim(-0.6, 3.6)
fig.text(0.01, -0.025, "probe, sandbox. delta = relative shift of the data's peak against the prediction; s = data width over predicted width; delta = 0 and s = 1 is a perfect prediction.\n"
         "Large markers: weighted mean over the cells with its error; faint markers: the single cells (psi(2S): cells 17 and 18 left out). The trained parameters come from J/psi and Z only.", fontsize=7)
fig.savefig(os.path.join(FIG, "fig_c_summary_v2.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("done")
