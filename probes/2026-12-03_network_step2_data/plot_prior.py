# -*- coding: utf-8 -*-
"""Two figures for "what goes in, what comes out, and the prior against the data" (probe; data readings are not results).

Figure 1  input_output_spectra.png   (reads nd_spectra.npz / nd_spectra.json, written by nd_spectra.py)
    The pair mass of the model's input (truth-level pairs), of its output (kernel alone; kernel plus the fields of
    step two) and of the data, J/psi and Z; below, data / (model + background).
Figure 2  prior_and_data.png         (reads nd_vtx_run.json only: stored numbers, no new run)
    The four numbers per eta bin that do not depend on phi (scale, K, L, charge-odd constant): the prior's band
    against what the data give, with the muon directions as stored and with phi moved to the decay point; below,
    posterior error / prior width of the forty stored functionals with the two lines 0.316 and 0.949.
usage: python -B plot_prior.py -> figures/2026-12-03_network_step2_data/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_step2_data")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
BLUE, ORANGE, GREEN, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"       # validated as a categorical set (validate_palette.py, light surface)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
BOX = dict(facecolor=SURF, edgecolor="none", alpha=0.88, pad=2.5)
EDGES = -2.4 + 0.6 * np.arange(9)
CEN = 0.5 * (EDGES[:-1] + EDGES[1:])


def clean(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def steps(ax, edges, y, **kw):
    ax.step(edges, np.r_[y, y[-1]], where="post", **kw)


def figure_spectra():
    S = np.load(os.path.join(HERE, "nd_spectra.npz"))
    J = json.load(open(os.path.join(HERE, "nd_spectra.json"), encoding="utf-8"))
    fig = plt.figure(figsize=(16.6, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=(3.1, 1.0), hspace=0.07, wspace=0.16, left=0.055, right=0.985, top=0.90, bottom=0.075)
    cfgs = (("J", 10, (2.82, 3.38), "pair mass  [GeV]", "pairs per 5 MeV", 1e3, "MeV", (0.72, 1.28)),
            ("Z", 50, (77.0, 105.0), "pair mass  [GeV]", "pairs per 0.5 GeV", 1.0, "GeV", (0.90, 1.10)))
    handles = None
    for col, (res, nb, xr, xlab, ylab, unit, uname, rr) in enumerate(cfgs):
        ax, ar = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        e = S[res + "_edges"][::nb]
        reb = lambda a: a.reshape(-1, nb).sum(axis=1)
        truth, bare, fit = (reb(S["%s_model_%s" % (res, k)]) for k in ("truth", "bare", "fit"))
        b_bare, b_fit = reb(S[res + "_background_bare"]), reb(S[res + "_background_fit"])
        data = reb(S[res + "_data_os"])
        cen = 0.5 * (e[:-1] + e[1:])
        show = (cen > xr[0]) & (cen < xr[1])
        lo, hi = J[res]["window"]
        floor = 30.0 if res == "J" else 0.0
        h0 = ax.fill_between(e, np.r_[np.maximum(truth, floor), max(truth[-1], floor)], floor, step="post", color=GREEN, alpha=0.30, lw=0, zorder=1)
        steps(ax, e, np.maximum(truth, floor), color=GREEN, lw=1.1, zorder=2)
        h3, = ax.step(e, np.r_[b_fit, b_fit[-1]], where="post", color=MUTE, lw=1.0, ls=(0, (1, 2)), zorder=2)
        h1, = ax.step(e, np.r_[bare + b_bare, (bare + b_bare)[-1]], where="post", color=ORANGE, lw=1.4, ls=(0, (5, 2)), zorder=3)
        h2, = ax.step(e, np.r_[fit + b_fit, (fit + b_fit)[-1]], where="post", color=BLUE, lw=1.6, zorder=4)
        h4 = ax.errorbar(cen[show], data[show], yerr=np.sqrt(data[show]), fmt="o", ms=3.0, color=INK, mec=SURF, mew=0.4, lw=0.7, zorder=5)
        handles = (h0, h1, h2, h3, h4)
        for v in (lo, hi):
            ax.axvline(v, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
            ar.axvline(v, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
        m, d = J[res]["model"], J[res]["data"]
        txt = ("half width of the central 68%% inside the window\n"
               "  input (truth)            %7.2f %s\n"
               "  output, kernel alone     %7.2f %s\n"
               "  output, kernel + fields  %7.2f %s\n"
               "  data minus background    %7.2f %s"
               % (unit * m["s68_truth"], uname, unit * m["s68_bare"], uname, unit * m["s68_fit"], uname, unit * d["s68_data_minus_background"], uname))
        if res == "J":
            ax.set_yscale("log")
            ax.set_ylim(floor, 6e6)
            for sgn in (-1.0, 1.0):
                a, b = sorted((J[res]["m0"] + sgn * 0.17, J[res]["m0"] + sgn * 0.26))
                ax.axvspan(a, b, color=BAND, lw=0, zorder=0)
                ax.text(0.5 * (a + b), 42.0, "side band", ha="center", va="bottom", fontsize=7.6, color=INK2)
            ax.text(0.985, 0.975, txt + "\n%.0f%% of the input lies within 3 MeV of the pole" % (100.0 * m["truth_weight_within_3MeV_of_m0"]),
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.0, family="monospace", color=INK, bbox=BOX, zorder=6)
            ax.set_title("a  J/psi (softer muon above 8 GeV, harder above 13): the input is a spike; all of the width is the detector's", loc="left", color=INK)
        else:
            ax.set_ylim(0.0, 1.13 * max(truth.max(), data.max()))
            ax.text(0.985, 0.975, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.0, family="monospace", color=INK, bbox=BOX, zorder=6)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "%.0f" % (v / 1e3)))
            ylab = "thousand pairs per 0.5 GeV"
            ax.set_title("b  Z: the input already has the width of the line; the detector adds little", loc="left", color=INK)
        ax.text(lo, ax.get_ylim()[1] * (0.45 if res == "J" else 0.985), " window of the rows", ha="left", va="top", fontsize=7.6, color=INK2)
        ax.set_xlim(*xr)
        ax.set_ylabel(ylab)
        ax.set_xticklabels([])
        clean(ax)
        # ---- ratio
        err = np.sqrt(np.maximum(data, 1.0))
        for model, colr, off, mk in ((bare + b_bare, ORANGE, -0.18, "D"), (fit + b_fit, BLUE, 0.18, "o")):
            ok = show & (model > 0)
            ar.errorbar(cen[ok] + off * (e[1] - e[0]), data[ok] / model[ok], yerr=err[ok] / model[ok], fmt=mk, ms=2.8, color=colr, mec=SURF, mew=0.3, lw=0.6, zorder=3)
        ar.axhline(1.0, color=INK, lw=0.8, zorder=1)
        ar.set_xlim(*xr)
        ar.set_ylim(*rr)
        ar.set_xlabel(xlab)
        ar.set_ylabel("data / (output + background)")
        clean(ar)
    fig.legend(handles, ("input: truth-level pairs (generator, after radiation)", "output: kernel alone (zero fields) + background",
                         "output: kernel + learned fields + background", "background (J/psi: line through the side bands; Z: 1.5 x same-sign pairs)",
                         "data, opposite-sign pairs"),
               loc="upper center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.52, 0.995), columnspacing=2.2, handlelength=2.6)
    fig.text(0.055, 0.012, "Probe; data readings are not results.  Model pools: 10.5 million pairs (J/psi), 10.7 million (Z), all pairs, no row selection.  "
             "Fields: step two, window 2 sigma68, muon directions as stored.  Outputs are normalised to the data's signal in the window of the rows.",
             fontsize=7.8, color=INK2)
    p = os.path.join(OUT, "input_output_spectra.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)


def figure_prior():
    R = json.load(open(os.path.join(HERE, "nd_vtx_run.json"), encoding="utf-8"))["runs"]
    stored, moved = R["same_n2.0"], R["vtxdrop_n2.0"]
    fig = plt.figure(figsize=(16.6, 9.4))
    gs = fig.add_gridspec(2, 4, height_ratios=(1.25, 1.0), hspace=0.36, wspace=0.27, left=0.05, right=0.985, top=0.885, bottom=0.085)
    panels = (("a  Mass scale (phi-mean of E)", 0, 1e3, "scale  [10$^{-3}$]"),
              ("b  Stretch of the resolution, K", 16, 1.0, "K"),
              ("c  Energy loss, L", 24, 1e3, "L  [MeV]"),
              ("d  Charge-odd constant (phi-mean of O)", 8, 1e3, "phi-mean of O  [10$^{-3}$]"))
    handles = None
    for i, (title, a, f, ylab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        pri = f * np.array(stored["prior_sd"][a:a + 8])
        hb = ax.fill_between(EDGES, np.r_[-pri, -pri[-1]], np.r_[pri, pri[-1]], step="post", color=BAND, lw=0, zorder=0)
        ax.axhline(0.0, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        hs = ax.errorbar(CEN - 0.085, f * np.array(stored["est"][a:a + 8]), yerr=f * np.array(stored["sd"][a:a + 8]), fmt="D", ms=5.0, color=ORANGE, mec=SURF, mew=0.8, lw=1.3, zorder=3)
        hm = ax.errorbar(CEN + 0.085, f * np.array(moved["est"][a:a + 8]), yerr=f * np.array(moved["sd"][a:a + 8]), fmt="o", ms=5.6, color=BLUE, mec=SURF, mew=0.8, lw=1.3, zorder=4)
        handles = (hb, hs, hm)
        ax.set_title(title, loc="left", color=INK)
        ax.set_ylabel(ylab)
        ax.set_xticks(EDGES)
        ax.set_xticklabels(["%.1f" % v for v in EDGES], fontsize=8)
        ax.set_xlabel("muon eta")
        clean(ax)
    fig.legend(handles, ("prior: its centre (zero) and one prior width either side", "data, muon directions as stored  (error bar: posterior error)",
                         "data, phi moved to the decay point, unmovable pairs dropped"),
               loc="upper center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.52, 0.985), columnspacing=2.4)
    # ---- the forty functionals: posterior error / prior width
    ax = fig.add_subplot(gs[1, :])
    rho_s, rho_m = np.array(stored["rho"]), np.array(moved["rho"])
    groups = (("mass scale", 0, 8), ("phi-mean of O", 8, 8), ("stretch K", 16, 8), ("energy loss L", 24, 8), ("common\nphi-mean of O", 32, 1), ("differences of the phi-mean of O\nbetween neighbouring eta bins", 33, 7))
    order = (0, 2, 3, 1, 4, 5)
    xpos, x0 = np.zeros(40), 0.0
    for gi in order:
        lab, a, n = groups[gi]
        xs = x0 + np.arange(n)
        xpos[a:a + n] = xs
        ax.text(xs.mean(), 1.105, lab, ha="center", va="bottom", fontsize=8.6, color=INK)
        if n == 8:
            for xx, c in zip(xs, CEN):
                ax.text(xx, -0.045, "%+.1f" % c, ha="center", va="top", fontsize=7.2, color=INK2)
        elif n == 7:
            for k, xx in enumerate(xs):
                ax.text(xx, -0.045, "%+.1f" % EDGES[k + 1], ha="center", va="top", fontsize=7.2, color=INK2)
        x0 = xs[-1] + 2.2
    ax.axhspan(0.949, 1.2, color=BAND, lw=0, zorder=0)
    for y in (0.316, 0.949):
        ax.axhline(y, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    xr = x0 - 2.2 + 0.8
    ax.text(xr + 0.25, 0.158, "fixed by the data", ha="left", va="center", fontsize=8.6, color=INK)
    ax.text(xr + 0.25, 0.632, "partly", ha="left", va="center", fontsize=8.6, color=INK)
    ax.text(xr + 0.25, 1.02, "back to the prior", ha="left", va="center", fontsize=8.6, color=INK)
    ax.vlines(xpos, 0.0, rho_m, color=GRID, lw=1.0, zorder=1)
    ax.annotate("posterior error 2.8e-4 = the prior's width\nalong a pure constant: the rows add nothing to it", xy=(xpos[32], rho_m[32]), xytext=(xpos[32] + 0.55, 0.86),
                fontsize=7.6, color=INK2, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.plot(xpos - 0.13, rho_s, "D", ms=4.6, color=ORANGE, mec=SURF, mew=0.7, zorder=3)
    ax.plot(xpos + 0.13, rho_m, "o", ms=5.2, color=BLUE, mec=SURF, mew=0.7, zorder=4)
    ax.set_xlim(-0.9, xr + 3.6)
    ax.set_ylim(0.0, 1.1)
    ax.set_xticks([])
    ax.set_ylabel("posterior error / prior width")
    ax.set_title("e  How much of each number is the data's (lines at 0.316 and 0.949; numbers under the points: eta of the bin, or of the boundary)", loc="left", color=INK, pad=30)
    clean(ax)
    fig.text(0.05, 0.012, "Probe; data readings are not results.  Step two of the network route, window 2 sigma68, fine-grid solution.  The prior's width is that of the whole prior "
             "(bin averages plus smoothness) for the same functional.  K's posterior error is known to be too small by about 1.45 (closed world).", fontsize=7.8, color=INK2)
    p = os.path.join(OUT, "prior_and_data.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    figure_prior()
    if os.path.exists(os.path.join(HERE, "nd_spectra.npz")):
        figure_spectra()
