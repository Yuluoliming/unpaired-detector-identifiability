# -*- coding: utf-8 -*-
"""Figures of the held-out interpolation probe (probe, sandbox).  Reads ho_fit_results.json and ho_fit_curves.npz.
(a) Upsilon region, (b) psi(2S) region: data, fixed-template fits V0/V1/V2, background, pulls; two cell groups.
(c) summary: combined delta and s per resonance and variant.  No arguments."""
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
os.makedirs(FIG, exist_ok=True)
BG, TXT = "#fcfcfb", "#3a3a3a"
COL = {"V0": "#2a78d6", "V1": "#eb6834", "V2_honest": "#1baf7a"}
LAB = {"V0": "V0 kernel only", "V1": "V1 joint fit", "V2_honest": "V2 fit + fields"}
R = json.load(open(os.path.join(HERE, "ho_fit_results.json")))
Cv = np.load(os.path.join(HERE, "ho_fit_curves.npz"))
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.edgecolor": TXT,
                     "figure.facecolor": BG, "axes.facecolor": BG, "font.size": 9})


def spectrum_fig(region, key, curve_prefix, title, fname, groups, cells_label):
    ed = H.edges(region)
    ce = 0.5 * (ed[1:] + ed[:-1])
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.05})
    for gi, cells in enumerate(groups):
        a, p = ax[0, gi], ax[1, gi]
        osum = sum(Cv["%s_V1_%d_os" % (curve_prefix, c)] for c in cells)
        a.errorbar(ce, osum, yerr=np.sqrt(np.maximum(osum, 1)), fmt="o", ms=2.5, color=TXT, lw=0.6, label="data (OS)")
        bk = sum(Cv["%s_V1_%d_bkg" % (curve_prefix, c)] for c in cells)
        a.plot(ce, bk, color="#888888", lw=1.0, ls="--", label="background (V1 fit)")
        for v in ("V0", "V1", "V2_honest"):
            mu = sum(Cv["%s_%s_%d_mu" % (curve_prefix, v, c)] for c in cells)
            var = sum(Cv["%s_%s_%d_var" % (curve_prefix, v, c)] for c in cells)
            a.plot(ce, mu, color=COL[v], lw=1.2, label=LAB[v])
            p.plot(ce, (osum - mu) / np.sqrt(var), color=COL[v], lw=0.9)
        a.set_title(cells_label[gi], fontsize=9)
        if gi == 0:
            a.set_ylabel("pairs per %.0f MeV" % (1000 * (ed[1] - ed[0])))
            p.set_ylabel("pull")
            a.legend(frameon=False, fontsize=8)
        p.axhline(0, color=TXT, lw=0.5)
        p.set_ylim(-8, 8)
        p.set_xlabel("m(mu mu) [GeV]")
        for s_ in (a, p):
            s_.grid(alpha=0.15)
    fig.suptitle(title, fontsize=10, y=0.97)
    fig.text(0.01, 0.005, "probe, sandbox: fixed-template fits (no shift/width freedom); numbers are not results", fontsize=7)
    fig.savefig(os.path.join(FIG, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


spectrum_fig("Ups", "Ups_weighted", "Ups_weighted", "Upsilon region (Y(1S) 9.46, Y(2S) 10.02, Y(3S) 10.36 GeV; templates pT-reweighted)",
             "fig_a_upsilon.png", ((2, 3, 7, 8), (12, 13, 17, 18)), ("cells 2,3,7,8 (|eta| < 1.2 rows)", "cells 12,13,17,18 (|eta| > 1.2 rows)"))
spectrum_fig("psi2S", "psi2S", "psi2S", "psi(2S) region (3.686 GeV)", "fig_b_psi2s.png", ((2, 3, 7, 8), (12, 13, 17, 18)),
             ("cells 2,3,7,8 (|eta| < 1.2 rows)", "cells 12,13,17,18 (|eta| > 1.2 rows)"))

# ---- summary
pts = [("Jpsi", "Jpsi", 3.0969, True, "J/psi"), ("psi2S", "psi2S", 3.6861, False, "psi(2S)"),
       ("Ups_weighted", "Ups", 9.4603, False, "Y(1S,2S,3S)\ncommon fit"), ("Z", "Z", 91.1876, True, "Z")]
fig, ax = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"hspace": 0.06})
for ri, (kk, tag) in enumerate((("combined_delta1e4", "combined delta [1e-4]"), ("combined_s", "combined width scale s"))):
    a = ax[ri]
    for vi, v in enumerate(("V0", "V1", "V2_honest")):
        xs, ys, es = [], [], []
        for key, reg, m, used, lab in pts:
            c = R[key]["variants"][v][kk]
            xs.append(m * (1 + 0.06 * (vi - 1)))
            ys.append(c["mean"])
            es.append(c["err"])
        a.errorbar(xs, ys, yerr=es, fmt="o", ms=5, color=COL[v], capsize=3, label=LAB[v])
    a.axhline(0 if ri == 0 else 1, color=TXT, lw=0.6)
    a.set_ylabel(tag)
    a.set_xscale("log")
    a.grid(alpha=0.15)
    for key, reg, m, used, lab in pts:
        a.axvline(m, color="#bbbbbb", lw=0.5, ls=":")
    if ri == 0:
        a.legend(frameon=False, fontsize=8, loc="center left")
        ya = a.get_ylim()[1]
        for i_, (key, reg, m, used, lab) in enumerate(pts):
            a.text(m, ya + (0.0 if i_ % 2 == 0 else 1.4), ("used: " if used else "held out: ") + lab.replace(chr(10), " "), ha="center", va="bottom", fontsize=8)
a_ = ax[1]
a_.set_xlabel("resonance mass [GeV] (log axis)")
a_.set_xticks([3.0969, 3.6861, 9.4603, 91.1876])
a_.set_xticklabels(["3.10   ", "   3.69", "9.46", "91.2"])
a_.minorticks_off()
fig.text(0.01, 0.005, "probe, sandbox. delta = 0, s = 1 is a perfect prediction. V1 and V2 were fitted on J/psi and Z (kbase3); error bars: weighted mean over cells", fontsize=7)
fig.subplots_adjust(top=0.88)
fig.savefig(os.path.join(FIG, "fig_c_summary.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("figures written to", FIG)
