# -*- coding: utf-8 -*-
"""Figures of the interpolation with the network alone (probe; numbers are not results).

Reads gi_fit_results_p1.json and gi_fit_curves_p1.npz; writes to figures/2026-12-04_network_interpolation/
  interpolation_spectra.png   the two held-out regions: data against three predictions, templates fixed
  interpolation_summary.png   what the data still ask of each prediction: a shift of the peak and a stretch of the width
  width_by_cell.png           the stretch cell by cell
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_heldout_interpolation"))
import ho_common as H  # noqa: E402

FIG = os.path.join(ROOT, "figures", "2026-12-09_global_track_rule")
BLUE, ORANGE, GREEN, MUTE, SURF, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
R = json.load(open(os.path.join(HERE, "gi_fit_results_p1.json"), encoding="utf-8"))
C = R["configurations"]
Z = np.load(os.path.join(HERE, "gi_fit_curves_p1.npz"))
INNER, OUTER = (2, 3, 7, 8), (12, 13, 17, 18)


def style(ax, grid="both"):
    ax.set_facecolor(SURF)
    ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)


def summed(conf, variant, cells, what):
    ci = C[conf]["index"]
    variant = "V0" if variant == "B" else variant
    return sum(Z["%d|%s|%d|%s" % (ci, variant, c, what)] for c in cells)


def data_of(conf, cells):
    ci = C[conf]["index"]
    return sum(Z["%d|os|%d" % (ci, c)] for c in cells)


def spectra():
    rows = (("psi2S", r"$\psi$(2S) region (held out).  Data under the rule: moved to the decay point; pairs that cannot be moved dropped", "pairs per 5 MeV",
             (("psi2S|rule, SS all", "B", MUTE, "kernel alone"), ("psi2S|rule, SS all", "V1p", ORANGE, "kernel + twelve parameters"),
              ("psi2S|rule, SS all", "N", BLUE, "kernel + fields of the network route (solved on a fine grid)"))),
            ("Ups", r"$\Upsilon$ region (held out).  Three lines fitted together", "pairs per 20 MeV",
             (("Ups|weighted", "B", MUTE, "kernel alone"), ("Ups|weighted, reference V1", "V1", ORANGE, "kernel + twelve parameters"),
              ("Ups|weighted", "N", BLUE, "kernel + fields of the network route (solved on a fine grid)"))))
    fig = plt.figure(figsize=(12.0, 11.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    subs = fig.subfigures(2, 1)
    handles = None
    for ri, (reg, title, ylab, series) in enumerate(rows):
        sf = subs[ri]
        sf.patch.set_facecolor(SURF)
        gs = sf.add_gridspec(2, 2, height_ratios=[3, 1.2])
        ed = H.edges(reg)
        xc = 0.5 * (ed[1:] + ed[:-1])
        for gi, (cells, gl) in enumerate(((INNER, r"mean $|\eta|$ of the pair below 1.2 (cells 2, 3, 7, 8)"), (OUTER, r"mean $|\eta|$ of the pair above 1.2 (cells 12, 13, 17, 18)"))):
            a, p = sf.add_subplot(gs[0, gi]), sf.add_subplot(gs[1, gi])
            style(a), style(p)
            d = data_of(series[2][0], cells)
            a.plot(xc, summed(series[2][0], "N", cells, "bkg"), color=INK2, lw=1.0, ls=(0, (4, 3)), label="background of the fit (same-sign pairs times a straight line)")
            chis = []
            for conf, v, col, lab in series:
                mu, var = summed(conf, v, cells, "mu"), summed(conf, v, cells, "var")
                chis.append("%s %.0f" % (lab.split(" (")[0].replace("kernel + ", ""), float(((d - mu) ** 2 / var).sum())))
                a.plot(xc, mu, color=col, lw=2.0 if v == "N" else 1.4, label=lab, zorder=3 if v == "N" else 2)
                p.plot(xc, (d - mu) / np.sqrt(var), color=col, lw=1.5 if v == "N" else 1.1, zorder=3 if v == "N" else 2)
            a.errorbar(xc, d, yerr=np.sqrt(np.maximum(d, 1.0)), fmt="o", ms=2.6, color=INK, elinewidth=0.7, label="data (opposite sign)", zorder=4)
            a.set_title(gl, fontsize=9.5, color=INK, loc="left")
            a.set_ylabel(ylab, fontsize=9, color=INK2)
            a.set_xticklabels([])
            a.set_ylim(0, None)
            p.axhline(0, color=INK2, lw=0.8)
            p.set_ylim(-9, 9)
            p.set_ylabel("(data $-$ model) / error", fontsize=8.5, color=INK2)
            p.set_xlabel("pair mass [GeV]", fontsize=9, color=INK2)
            p.set_title(r"$\chi^2$ over %d bins:  " % xc.size + ",  ".join(chis), fontsize=8.4, color=INK2, loc="left")
            if handles is None:
                handles = a.get_legend_handles_labels()
        sf.suptitle(title, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.legend(handles[0], handles[1], loc="outside lower center", ncol=3, fontsize=8.6, frameon=False)
    fig.suptitle(r"The fields fixed by J/$\psi$ and Z predict the spectra of the resonances in between (templates fixed: no shift, no stretch; probe, numbers are not results)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "interpolation_spectra.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


def all_cells():
    """One view of the four regions with every cell summed (the fits are made cell by cell; the sum is for display)."""
    onia, zc = INNER + OUTER, (4, 8, 9, 13, 14)
    rows = ((r"Held out: not used to fix the fields",
             (("psi2S", r"$\psi$(2S), data under the rule", "pairs per 5 MeV", onia,
               (("psi2S|rule, SS all", "B"), ("psi2S|rule, SS all", "V1p"), ("psi2S|rule, SS all", "N"))),
              ("Ups", r"$\Upsilon$(1S), (2S), (3S), fitted together, global-track rule", "pairs per 20 MeV", onia,
               (("Ups|glob, SS all|weighted, reference V1", "B"), ("Ups|glob, SS all|weighted, reference V1", "V1"), ("Ups|glob, SS all|weighted, reference N", "N"))))),
            (r"Used in training: the fields were fixed on these two (rows of mean mass and variance, not these spectra)",
             (("Jpsi", r"J/$\psi$, data under the rule", "pairs per 5 MeV", onia,
               (("Jpsi|rule, SS all", "B"), ("Jpsi|rule, SS all", "V1p"), ("Jpsi|rule, SS all", "N"))),
              ("Z", "Z, global-track rule", "pairs per 0.5 GeV", zc, (("Z|glob, SS all", "B"), ("Z|glob, SS all", "V1p"), ("Z|glob, SS all", "N"))))))
    look = {"B": (MUTE, 1.4, "kernel alone"), "V1": (ORANGE, 1.4, "kernel + twelve parameters"), "V1p": (ORANGE, 1.4, "kernel + twelve parameters"),
            "N": (BLUE, 2.0, "kernel + fields of the network route (solved on a fine grid)")}
    fig = plt.figure(figsize=(12.0, 11.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    subs = fig.subfigures(2, 1)
    handles = {}
    for sf, (rowtitle, regs) in zip(subs, rows):
        sf.patch.set_facecolor(SURF)
        gs = sf.add_gridspec(2, 2, height_ratios=[3, 1.2])
        for gi, (reg, title, ylab, cells, series) in enumerate(regs):
            ed = H.edges(reg)
            xc = 0.5 * (ed[1:] + ed[:-1])
            a, p = sf.add_subplot(gs[0, gi]), sf.add_subplot(gs[1, gi])
            style(a), style(p)
            d = data_of(series[2][0], cells)
            a.plot(xc, summed(series[2][0], "N", cells, "bkg"), color=INK2, lw=1.0, ls=(0, (4, 3)), label="background of the fit (same-sign pairs times a straight line)")
            chis = []
            for conf, v in series:
                if "%d|%s|%d|mu" % (C[conf]["index"], "V0" if v == "B" else v, cells[0]) not in Z.files:
                    continue                                   # kernel alone is not stored for the charmonium configurations of this run
                col, lw, lab = look[v]
                mu, var = summed(conf, v, cells, "mu"), summed(conf, v, cells, "var")
                chis.append("%s %.0f" % (lab.split(" (")[0].replace("kernel + ", ""), float(((d - mu) ** 2 / var).sum())))
                a.plot(xc, mu, color=col, lw=lw, label=lab, zorder=3 if v == "N" else 2)
                p.plot(xc, (d - mu) / np.sqrt(var), color=col, lw=1.5 if v == "N" else 1.1, zorder=3 if v == "N" else 2)
            a.errorbar(xc, d, yerr=np.sqrt(np.maximum(d, 1.0)), fmt="o", ms=2.6, color=INK, elinewidth=0.7, label="data (opposite sign)", zorder=4)
            a.set_title("%s  (all %d cells summed)" % (title, len(cells)), fontsize=9.5, color=INK, loc="left")
            a.set_ylabel(ylab, fontsize=9, color=INK2)
            a.set_xticklabels([])
            a.set_ylim(0, None)
            p.axhline(0, color=INK2, lw=0.8)
            lim = 9 if reg in ("psi2S", "Ups") else 30
            p.set_ylim(-lim, lim)
            p.set_ylabel("(data $-$ model) / error", fontsize=8.5, color=INK2)
            p.set_xlabel("pair mass [GeV]", fontsize=9, color=INK2)
            cap = r"$\chi^2$ over %d bins:  " % xc.size + ",  ".join(chis[:2]) + (chr(10) + chis[2] if len(chis) > 2 else "")
            p.set_title(cap, fontsize=8.4, color=INK2, loc="left")
            for hh, ll in zip(*a.get_legend_handles_labels()):
                handles.setdefault(ll, hh)                     # every label once, whichever panel has it
        sf.suptitle(rowtitle, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.legend(list(handles.values()), list(handles.keys()), loc="outside lower center", ncol=3, fontsize=8.6, frameon=False)
    fig.suptitle("All cells together: data against three predictions (templates fixed: no shift, no stretch; probe; fields refit on Z under the global-track rule; numbers are not results)\n"
                 "'under the rule': each muon's direction moved to the decay point, pairs that cannot be moved dropped",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "interpolation_all_cells.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)



if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    all_cells()
