# -*- coding: utf-8 -*-
"""Figures: input (truth), output and data of the interpolation, in the style of the figure of 2026-12-03 (probe).

Ziqing 2026-12-04: "以及内推的结果也把Y和Psi2s的真值带上，像这张图里的input".
Reads ni_fit_results.json, ni_fit_curves.npz, the templates ni_<line>.npz and the truth histograms
ni_truth_<line>.npz (ni_truth.py); writes to figures/2026-12-04_network_interpolation/
  interpolation_with_truth.png   the two held-out regions (psi(2S); the three Upsilon lines)
  trained_with_truth.png         the two regions used in training (J/psi; Z), same drawing
and ni_truth_widths.json (the numbers printed in the panels).

What is drawn, all cells summed (the fits are made cell by cell, templates fixed: no shift, no stretch)
  input    per cell and line: yield of the fit with the fields x (truth histogram x pT weights) / (sum of the N
           template x pT weights): the same pairs, weights and normalisation as the output, at their generated mass
  outputs  the fitted model of the variant B (kernel alone, no field) and of N (kernel + fields of the network
           route), each with its own fitted background
  background  that of the fit with N (same-sign pairs times a straight line in mass)
Half widths (display only): half of the central 68.27 percent interval inside the line's width window
  input    on the micro grid of ni_truth.py (0.02 MeV; Z: 1 MeV)
  outputs  the line's own fitted contribution on the data's bins whose centres lie inside the window
  data     opposite-sign pairs minus the fitted background of N minus the other lines of N, same bins; the error is
           the spread over 300 Poisson replicas of the opposite-sign counts (background held fixed)

Known answer (before the first run)
  KP1  rebuilding the N line from the stored template (yield x template x pT weights / total) returns the curve the
       fit stored ("lines"): largest |difference| below 1e-9 of the largest bin, in every cell of every region.
Prediction (2026-12-04, before the first run; probability)
  PT5 (0.6)  half widths inside the window, all cells summed: the output with the fields is within 3 percent of
             data minus background for psi(2S) and for Upsilon(1S); the kernel alone is narrower than the data by
             4 to 12 percent in both.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_heldout_interpolation"))
import ho_common as H  # noqa: E402

FIG = os.path.join(ROOT, "figures", "2026-12-04_network_interpolation")
CACHE = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
BLUE, ORANGE, GREEN, MUTE, SURF, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
R = json.load(open(os.path.join(HERE, "ni_fit_results.json"), encoding="utf-8"))
C = R["configurations"]
Z = np.load(os.path.join(HERE, "ni_fit_curves.npz"))
ONIA, ZC = (2, 3, 7, 8, 12, 13, 17, 18), (4, 8, 9, 13, 14)
LINES = {"Jpsi": ["Jpsi"], "psi2S": ["psi2S"], "Ups": ["Y1S", "Y2S", "Y3S"], "Z": ["Z"]}
# region: (configuration of B and N, configuration and variant of the twelve parameters, cells, line of the width table, log axis)
SETUP = {"psi2S": ("psi2S|rule, SS all", ("psi2S|rule, SS all", "V1p"), ONIA, "psi2S", True),
         "Ups": ("Ups|weighted", ("Ups|weighted, reference V1", "V1"), ONIA, "Y1S", True),
         "Jpsi": ("Jpsi|rule, SS all", ("Jpsi|rule, SS all", "V1p"), ONIA, "Jpsi", True),
         "Z": ("Z", ("Z", "V1"), ZC, "Z", False)}
_M, _T = {}, {}


def model(line):
    if line not in _M:
        z = np.load(os.path.join(CACHE, "ni_%s.npz" % line))
        _M[line] = {"cells": [int(c) for c in z["cells"]], "N": z["N"][0]}
    return _M[line]


def truth(line):
    if line not in _T:
        z = np.load(os.path.join(CACHE, "ni_truth_%s.npz" % line))
        _T[line] = {"cells": [int(c) for c in z["cells"]], "T": z["T"][0], "micro": z["micro"], "window": z["micro_window"], "width": float(z["micro_width"])}
    return _T[line]


def rebin(a, k=5):
    return a.reshape(a.shape[:-1] + (-1, k)).sum(axis=-1)


def s68(h, edges):
    cdf = np.maximum.accumulate(np.concatenate([[0.0], np.cumsum(h)]) / h.sum())
    q = np.interp([0.158655, 0.841345], cdf, edges)
    return 0.5 * float(q[1] - q[0])


def collect(reg):
    """Everything of one region summed over its cells."""
    conf, (conf12, v12), cells, wline, _ = SETUP[reg]
    lines, ci, ci12 = LINES[reg], C[conf]["index"], C[conf12]["index"]
    ed = H.edges(reg)
    nb = ed.size - 1
    out = {"edges": ed, "truth": np.zeros(nb), "kp1": 0.0, "micro": None}
    for k in ("os", "bkg", "muB", "muN", "mu12"):
        out[k] = np.zeros(nb)
    for k in ("lineB", "lineN", "line12", "otherN"):
        out[k] = np.zeros(nb)
    wl = lines.index(wline)
    for c in cells:
        out["os"] += Z["%d|os|%d" % (ci, c)]
        out["bkg"] += Z["%d|N|%d|bkg" % (ci, c)]
        out["muB"] += Z["%d|B|%d|mu" % (ci, c)]
        out["muN"] += Z["%d|N|%d|mu" % (ci, c)]
        out["mu12"] += Z["%d|%s|%d|mu" % (ci12, v12, c)]
        ln = Z["%d|N|%d|lines" % (ci, c)]
        out["lineB"] += Z["%d|B|%d|lines" % (ci, c)][wl]
        out["lineN"] += ln[wl]
        out["line12"] += Z["%d|%s|%d|lines" % (ci12, v12, c)][wl]
        out["otherN"] += ln.sum(axis=0) - ln[wl]
        for li, l in enumerate(lines):
            fw = np.array(C[conf]["fw"][str(c)][l], dtype=float)
            M, T = model(l), truth(l)
            hN = (M["N"][M["cells"].index(c)] * fw[:, None]).sum(axis=0)
            tot, y = hN.sum(), ln[li].sum()
            out["kp1"] = max(out["kp1"], float(np.abs(y * rebin(hN) / tot - ln[li]).max() / ln[li].max()))
            it = T["cells"].index(c)
            out["truth"] += y * rebin((T["T"][it] * fw[:, None]).sum(axis=0)) / tot
            if l == wline:
                mic = y * (T["micro"][it].astype(np.float64) * fw[:, None]).sum(axis=0) / tot
                out["micro"] = mic if out["micro"] is None else out["micro"] + mic
    T = truth(wline)
    lo, hi = float(T["window"][0]), float(T["window"][1])
    xc = 0.5 * (ed[1:] + ed[:-1])
    k = (xc >= lo) & (xc < hi)
    ek = np.concatenate([ed[:-1][k], [ed[1:][k][-1]]])
    sig = out["os"] - out["bkg"] - out["otherN"]
    rng = np.random.default_rng(20261204)
    rep = [s68((rng.poisson(out["os"]) - out["bkg"] - out["otherN"])[k], ek) for _ in range(300)]
    mic = out["micro"]
    cen = lo + T["width"] * (np.arange(mic.size) + 0.5)
    pole = H.POLES[wline]
    out["widths"] = {"line": wline, "window_GeV": [lo, hi], "input_truth": s68(mic, lo + T["width"] * np.arange(mic.size + 1)),
                     "output_kernel_alone": s68(out["lineB"][k], ek), "output_kernel_twelve_parameters": s68(out["line12"][k], ek),
                     "output_kernel_fields": s68(out["lineN"][k], ek), "data_minus_background": s68(sig[k], ek), "data_error": float(np.std(rep)),
                     "truth_share_within_3_MeV_of_the_pole": float(mic[np.abs(cen - pole) < 0.003].sum() / mic.sum()),
                     "truth_share_more_than_30_MeV_below_the_pole": float(mic[cen < pole - 0.030].sum() / mic.sum())}
    out["window"] = (lo, hi)
    return out


def style(ax, grid="y"):
    ax.set_facecolor(SURF)
    ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def fmt(v, unit):
    return ("%.2f GeV" % v) if unit == "GeV" else (("%.2f MeV" % (1e3 * v)) if v < 0.005 else ("%.1f MeV" % (1e3 * v)))


def panel(sf, reg, title, ylab, wname, ratio_lim, widths):
    d = collect(reg)
    log = SETUP[reg][4]
    ed = d["edges"]
    xc = 0.5 * (ed[1:] + ed[:-1])
    gs = sf.add_gridspec(2, 1, height_ratios=[3.1, 1.0])
    a, p = sf.add_subplot(gs[0]), sf.add_subplot(gs[1])
    style(a), style(p)
    scale = 1e-3 if not log else 1.0
    floor = float(d["bkg"].min()) / 80.0 if log else 0.0          # log axis: the floor follows the background, so that the radiation tail shows
    a.fill_between(ed, np.r_[d["truth"], d["truth"][-1]] * scale, floor * scale, step="post", color=GREEN, alpha=0.30, lw=0)
    h_in, = a.step(ed, np.r_[d["truth"], d["truth"][-1]] * scale, where="post", color=GREEN, lw=1.3)
    h_b, = a.step(ed, np.r_[d["muB"], d["muB"][-1]] * scale, where="post", color=ORANGE, lw=1.5, ls=(0, (5, 2)))
    h_n, = a.step(ed, np.r_[d["muN"], d["muN"][-1]] * scale, where="post", color=BLUE, lw=1.9)
    h_k, = a.plot(xc, d["bkg"] * scale, color=INK2, lw=1.0, ls=(0, (1, 2)))
    h_d = a.errorbar(xc, d["os"] * scale, yerr=np.sqrt(np.maximum(d["os"], 1.0)) * scale, fmt="o", ms=2.6, color=INK, elinewidth=0.7, zorder=4)
    lo, hi = d["window"]
    for v in (lo, hi):
        a.axvline(v, color=INK2, lw=0.9, ls=(0, (2, 2)))
        p.axvline(v, color=INK2, lw=0.9, ls=(0, (2, 2)))
    if log:
        a.set_yscale("log")
        a.set_ylim(floor, 6.0 * float(d["truth"].max()))
    else:
        a.set_ylim(0, 1.12 * float(max(d["truth"].max(), d["os"].max())) * scale)
    a.set_xlim(ed[0], ed[-1])
    a.set_xticklabels([])
    a.set_ylabel(ylab, fontsize=10, color=INK2)
    sf.suptitle(title, fontsize=10.8, color=INK, x=0.012, ha="left")
    w = d["widths"]
    unit = "GeV" if reg == "Z" else "MeV"
    rows = [("input (truth)", fmt(w["input_truth"], unit)), ("output, kernel alone", fmt(w["output_kernel_alone"], unit)),
            ("output, kernel + twelve parameters", fmt(w["output_kernel_twelve_parameters"], unit)),
            ("output, kernel + fields", fmt(w["output_kernel_fields"], unit)),
            ("data minus background", "%s +- %s" % (fmt(w["data_minus_background"], unit),
                                                    ("%.3f" % w["data_error"]) if unit == "GeV" else ("%.2f" % (1e3 * w["data_error"]))))]
    txt = "half width of the central 68%% inside the window, %s\n" % wname + "\n".join("%-36s %16s" % r for r in rows)
    if reg != "Z":
        txt += "\n%.0f%% of the input lies within 3 MeV of the pole; %.1f%% more than 30 MeV below it" % (
            100 * w["truth_share_within_3_MeV_of_the_pole"], 100 * w["truth_share_more_than_30_MeV_below_the_pole"])
    a.set_title(txt, loc="right", fontsize=8.5, family="monospace", color=INK)       # above the axes: no room inside next to three peaks
    a.text(lo, 0.02, " window", transform=a.get_xaxis_transform(), fontsize=8.2, color=INK2, va="bottom", ha="left")
    for mu, col in ((d["muB"], ORANGE), (d["muN"], BLUE)):
        p.errorbar(xc, d["os"] / mu, yerr=np.sqrt(np.maximum(d["os"], 1.0)) / mu, fmt="o", ms=2.6, color=col, elinewidth=0.7)
    p.axhline(1.0, color=INK, lw=0.9)
    p.set_ylim(*ratio_lim)
    p.set_xlim(ed[0], ed[-1])
    p.set_ylabel("data / (output + background)", fontsize=9.2, color=INK2)
    p.set_xlabel("pair mass  [GeV]", fontsize=10, color=INK2)
    widths[reg] = dict(w, KP1_largest_relative_difference=d["kp1"])
    return (h_in, h_b, h_n, h_k, h_d)


def figure(name, panels, suptitle, foot, widths):
    fig = plt.figure(figsize=(16.0, 9.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.085, 1.0, 0.06])
    subs = mid.subfigures(1, 2)
    hs = None
    for sf, args in zip(subs, panels):
        sf.patch.set_facecolor(SURF)
        hs = panel(sf, *args, widths)
    for s in (top, mid, bot):
        s.patch.set_facecolor(SURF)
    top.suptitle(suptitle, fontsize=11.6, color=INK, x=0.012, ha="left")
    top.legend(hs, ["input: truth-level pairs (generator, after radiation); the output's pairs and weights", "output: kernel alone (no field) + background",
                    "output: kernel + fields of the network route + background", "background of the fit (same-sign pairs times a straight line)",
                    "data, opposite-sign pairs"], loc="lower center", ncol=3, fontsize=9.4, frameon=False)
    bot.text(0.012, 0.5, foot, fontsize=8.8, color=INK2, ha="left", va="center")
    out = os.path.join(FIG, name)
    fig.savefig(out, dpi=125, facecolor=SURF)
    plt.close(fig)
    print(out)


def main():
    os.makedirs(FIG, exist_ok=True)
    widths = {}
    foot = ("Probe; data readings are not results.  All cells summed; the fits are made cell by cell with the templates fixed (no shift, no stretch).  "
            "Input and output are the same pairs with the same weights and the yields of the fit with the fields.\n"
            "Fields: step two of the network route (window 2 sigma68, the scale's wide prior), with the direction term.  "
            "'Under the rule': each muon's direction moved to the decay point, pairs that cannot be moved dropped.")
    figure("interpolation_with_truth.png",
           (("psi2S", r"a  $\psi$(2S), held out (data under the rule): the input is a spike with a radiation tail", "pairs per 5 MeV", r"$\psi$(2S)", (0.80, 1.20)),
            ("Ups", r"b  $\Upsilon$(1S), (2S), (3S), held out: three spikes; each tail runs under the line below it", "pairs per 20 MeV", r"$\Upsilon$(1S)", (0.80, 1.20))),
           r"Held-out resonances: what goes in (truth), what comes out (kernel alone; kernel + fields fixed on J/$\psi$ and Z), and the data", foot, widths)
    figure("trained_with_truth.png",
           (("Jpsi", r"a  J/$\psi$, used in training (data under the rule): the input is a spike; all of the width is the detector's", "pairs per 5 MeV", r"J/$\psi$", (0.75, 1.30)),
            ("Z", "b  Z, used in training: the input already has the width of the line; the detector adds little", "thousand pairs per 0.5 GeV", "Z", (0.90, 1.10))),
           "The two resonances used in training, drawn the same way (the fields were fixed on rows of mean mass and variance, not on these spectra)", foot, widths)
    kp1 = max(v["KP1_largest_relative_difference"] for v in widths.values())
    rel = {r: {k: widths[r][k] / widths[r]["data_minus_background"] - 1.0 for k in ("output_kernel_alone", "output_kernel_twelve_parameters", "output_kernel_fields")} for r in widths}
    pt5 = all(abs(rel[r]["output_kernel_fields"]) < 0.03 and -0.12 <= rel[r]["output_kernel_alone"] <= -0.04 for r in ("psi2S", "Ups"))
    out = {"label": "probe; display numbers of the figures with the truth; not results", "widths_GeV": widths, "output_over_data_minus_1": rel,
           "known_answers": {"KP1": {"largest_relative_difference": kp1, "pass": bool(kp1 < 1e-9)}},
           "predictions": {"PT5": {"hit": bool(pt5), "fields_psi2S": rel["psi2S"]["output_kernel_fields"], "fields_Ups": rel["Ups"]["output_kernel_fields"],
                                   "kernel_psi2S": rel["psi2S"]["output_kernel_alone"], "kernel_Ups": rel["Ups"]["output_kernel_alone"]}}}
    json.dump(out, open(os.path.join(HERE, "ni_truth_widths.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out["known_answers"]), json.dumps(out["predictions"]))
    for r, w in widths.items():
        print("%-6s %s: truth %.3f MeV | kernel %.2f | twelve %.2f | fields %.2f | data %.2f +- %.2f MeV | within 3 MeV %.3f, below 30 MeV %.4f" % (
            r, w["line"], 1e3 * w["input_truth"], 1e3 * w["output_kernel_alone"], 1e3 * w["output_kernel_twelve_parameters"], 1e3 * w["output_kernel_fields"],
            1e3 * w["data_minus_background"], 1e3 * w["data_error"], w["truth_share_within_3_MeV_of_the_pole"], w["truth_share_more_than_30_MeV_below_the_pole"]))


if __name__ == "__main__":
    main()
