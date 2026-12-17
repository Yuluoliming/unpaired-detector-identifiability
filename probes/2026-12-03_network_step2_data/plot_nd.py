# -*- coding: utf-8 -*-
"""Figure of step two of the network route on data (probe; data readings are not results).

Top row: scale, stretch K, energy loss L per coarse eta bin on data, for the four windows of the group rows, next to
the twelve-parameter values (kbase3).  Bottom row: the closed world: how far a J/psi-only low-mass tail of the size the
data suggest moves the same three numbers, per window.
usage: python -B plot_nd.py   (ND_PLOT_TAG=_smoke: the wiring products)
       -> figures/2026-12-03_network_step2_data/step2_on_data.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_step2_data")
os.makedirs(OUT, exist_ok=True)
TAG = os.environ.get("ND_PLOT_TAG", "")
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
# the three sigma68 windows: one hue, light to dark with the width (validated as an ordinal ramp); the frozen window: a second hue
WCOL = {"n1.5": "#86b6ef", "n2.0": "#2a78d6", "n2.5": "#104281", "frozen": "#eb6834"}
WLAB = {"n1.5": "1.5 sigma68", "n2.0": "2 sigma68 (main)", "n2.5": "2.5 sigma68", "frozen": "frozen window"}
WOFF = {"n1.5": -0.17, "n2.0": -0.055, "n2.5": 0.06, "frozen": 0.175}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
EDGES = -2.4 + 0.6 * np.arange(9)
CEN = 0.5 * (EDGES[:-1] + EDGES[1:])
INNER = np.array([False, False, True, True, True, True, False, False])      # |eta| < 1.2: the twelve-parameter group g0
PANELS = (("scale", 0, 1e3, "mass scale  [10$^{-3}$]", ("a_g0", "a_g1")),
          ("K", 16, 1.0, "stretch of the resolution, K", ("kappa_g0", "kappa_g1")),
          ("L", 24, 1e3, "energy loss, L  [MeV]", ("eps_g0", "eps_g1")))


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(EDGES)
    ax.set_xticklabels(["%.1f" % e for e in EDGES], fontsize=8)
    ax.set_xlabel("muon eta")


def main():
    kb = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    twelve = {n: (kb["theta"][i], kb["sigma"][i]) for i, n in enumerate(kb["names"])}
    world = json.load(open(os.path.join(HERE, "nd_world%s.json" % TAG), encoding="utf-8"))
    dpath = os.path.join(HERE, "nd_data_run%s.json" % TAG)
    data = json.load(open(dpath, encoding="utf-8")) if os.path.exists(dpath) else None
    fig, axs = plt.subplots(2, 3, figsize=(16.6, 8.9))

    # ---------------------------------------------------------------- top row: data
    for ax, (name, a, f, ylab, (k0, k1)) in zip(axs[0], PANELS):
        ref = np.where(INNER, twelve[k0][0], twelve[k1][0]) * f
        err = np.where(INNER, twelve[k0][1], twelve[k1][1]) * f
        ax.fill_between(EDGES, np.r_[ref - err, (ref - err)[-1]], np.r_[ref + err, (ref + err)[-1]], step="post", color=BAND, lw=0, zorder=0)
        ax.step(EDGES, np.r_[ref, ref[-1]], where="post", color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
        if data is not None:
            for w in ("n1.5", "n2.0", "n2.5", "frozen"):
                if w not in data["runs"]:
                    continue
                r = data["runs"][w]
                est, sd = f * np.array(r["est"][a:a + 8]), f * np.array(r["sd"][a:a + 8])
                main_w = (w == "n2.0")
                ax.errorbar(CEN + WOFF[w], est, yerr=sd, fmt=("o" if w != "frozen" else "D"), ms=(6.0 if main_w else 4.6), color=WCOL[w], mec=SURF, mew=0.8,
                            lw=(1.5 if main_w else 0.9), capsize=0, zorder=(5 if main_w else 3))
        ax.set_ylabel(ylab)
        tidy(ax)
    axs[0][0].set_title("a  Data: mass scale (phi-mean of E) per eta bin", loc="left", color=INK)
    axs[0][1].set_title("b  Data: stretch of the resolution, K", loc="left", color=INK)
    axs[0][2].set_title("c  Data: energy loss, L", loc="left", color=INK)
    h = [plt.Line2D([], [], marker=("o" if w != "frozen" else "D"), ms=(6.0 if w == "n2.0" else 4.6), color=WCOL[w], mec=SURF, mew=0.8, lw=0,
                     label="group rows in " + WLAB[w]) for w in ("n1.5", "n2.0", "n2.5", "frozen")]
    h += [plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 3)), label="top row: twelve-parameter fit (kbase3), band = its error")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.045, 0.972), frameon=False, fontsize=8.4, ncol=5, columnspacing=2.0, handletextpad=0.5)

    # ---------------------------------------------------------------- bottom row: the closed world with a tail
    tb = world["tail_bias"]
    keys = (("scale_bias", 1e3, "shift of the mass scale  [10$^{-3}$]"), ("K_bias", 1.0, "shift of K"), ("L_bias_MeV", 1.0, "shift of L  [MeV]"))
    for ax, (key, f, ylab), (name, a, f2, _, _) in zip(axs[1], keys, PANELS):
        sd = f2 * np.array(world["runs"]["n2.0_line"]["sd"][a:a + 8])
        ax.fill_between(EDGES, np.r_[-sd, -sd[-1]], np.r_[sd, sd[-1]], step="post", color=BAND, lw=0, zorder=0)
        ax.axhline(0.0, color=INK2, lw=0.7, zorder=1)
        for w in ("n1.5", "n2.0", "n2.5", "frozen"):
            main_w = (w == "n2.0")
            ax.plot(CEN + WOFF[w], f * np.array(tb[w][key]), ("o" if w != "frozen" else "D"), ms=(6.0 if main_w else 4.6), color=WCOL[w], mec=SURF, mew=0.8,
                    zorder=(5 if main_w else 3))
        ax.set_ylabel(ylab)
        tidy(ax)
    axs[1][0].set_title("d  Closed world: what a J/psi-only low-mass tail does to the scale", loc="left", color=INK)
    axs[1][1].set_title("e  Closed world: the same tail, read as resolution", loc="left", color=INK)
    axs[1][2].set_title("f  Closed world: the same tail, read as energy loss", loc="left", color=INK)
    fig.text(0.05, 0.482, "Bottom row, closed world (pseudo-data from a known truth): in the pseudo-data 5% of the J/psi muons lose momentum (2% on average), the model has no such tail.  "
             "Points: estimate with the tail minus estimate without.  Band: posterior error at 2 sigma68.", fontsize=8.4, color=INK2, va="bottom")
    fig.suptitle("Step two of the network route on data: scale, stretch and energy loss learnt by the fields from J/psi and Z rows, without the twelve-parameter layer.  "
                 "Probe; data readings are not results.", x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.905, bottom=0.065, wspace=0.22, hspace=0.36)
    fig.savefig(os.path.join(OUT, "step2_on_data%s.png" % TAG), dpi=160)
    print("wrote step2_on_data%s.png" % TAG)


def ordering():
    """Second figure: the mass split between the two charge orderings in phi (data only), and where it sits in the fit."""
    po, pr = os.path.join(HERE, "nd_ordering.json"), os.path.join(HERE, "nd_resid.json")
    if not (os.path.exists(po) and os.path.exists(pr)):
        return
    o = json.load(open(po, encoding="utf-8"))
    r = json.load(open(pr, encoding="utf-8"))
    POS, NEG = "#2a78d6", "#eb6834"                       # mu- at the larger phi / at the smaller phi (validated pair)
    fig = plt.figure(figsize=(16.6, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.62], width_ratios=[1.05, 1.0, 1.0], hspace=0.08, wspace=0.24)
    # ---- a: the two J/psi spectra and their relative difference
    sp = o["J/psi"]["barrel_spectra"]
    e = np.array(sp["edges"])
    c = 0.5 * (e[:-1] + e[1:])
    p, n = np.array(sp["positive"], float), np.array(sp["negative"], float)
    fp, fn = p / p.sum(), n / n.sum()
    ax = fig.add_subplot(gs[0, 0])
    ax.step(e, np.r_[fp, fp[-1]] * 1e2, where="post", color=POS, lw=1.5)
    ax.step(e, np.r_[fn, fn[-1]] * 1e2, where="post", color=NEG, lw=1.5)
    ax.set_ylabel("share of the pairs per 5 MeV  [%]")
    ax.set_title("a  J/psi, both muons |eta| < 1.2: the mass for the two charge orderings in phi", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelbottom=False)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.text(0.03, 0.93, "mu- at the larger phi", color=INK, fontsize=8.4, transform=ax.transAxes, va="top")
    ax.plot([0.015], [0.905], "s", ms=5, color=POS, transform=ax.transAxes, clip_on=False)
    ax.text(0.03, 0.84, "mu- at the smaller phi", color=INK, fontsize=8.4, transform=ax.transAxes, va="top")
    ax.plot([0.015], [0.815], "s", ms=5, color=NEG, transform=ax.transAxes, clip_on=False)
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (fp - fn) / (0.5 * (fp + fn))
        rel_err = np.sqrt(1.0 / np.maximum(p, 1.0) + 1.0 / np.maximum(n, 1.0))
    ax2.axhline(0.0, color=INK2, lw=0.7)
    ax2.errorbar(c, rel, yerr=rel_err, fmt="o", ms=3.0, color=INK, lw=0.8, capsize=0)
    ax2.set_ylabel("(larger - smaller) / mean")
    ax2.set_xlabel("dimuon mass  [GeV]")
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    for spn in ("top", "right"):
        ax2.spines[spn].set_visible(False)
    # ---- b: the split per resonance, relative
    ax = fig.add_subplot(gs[:, 1])
    names = ("J/psi", "psi(2S)", "Upsilon(1S)", "Z")
    ys = np.arange(len(names))[::-1].astype(float)
    ax.axvline(0.0, color=INK2, lw=0.7)
    for y, nme in zip(ys, names):
        m0 = {"J/psi": 3.0969, "psi(2S)": 3.6861, "Upsilon(1S)": 9.4603, "Z": 91.1876}[nme]
        for reg, dy, mfc in (("barrel", 0.13, INK), ("all_eta", -0.13, SURF)):
            s = o[nme][reg]["wide"]
            ax.errorbar([s["S_MeV"] / m0], [y + dy], xerr=[s["error_MeV"] / m0], fmt="o", ms=6.0, color=INK, mfc=mfc, mec=INK, mew=1.1, lw=1.2, capsize=0)
        s, sh = o[nme]["barrel"]["wide"], o[nme]["barrel"]["background_share_wide_window"]
        ax.text(0.22, y + 0.13, "%+.2f ± %.2f MeV   (background share %.0f%%)" % (s["S_MeV"], s["error_MeV"], 100 * sh), fontsize=8.0, color=INK2, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(-2.1, 2.3)
    ax.set_xlabel("mass(mu- at larger phi) - mass(mu- at smaller phi), over the mass  [10$^{-3}$]")
    ax.set_title("b  The same split for four resonances (pairs only, no model)", loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.plot([], [], "o", ms=6.0, color=INK, mfc=INK, label="both muons |eta| < 1.2")
    ax.plot([], [], "o", ms=6.0, color=INK, mfc=SURF, mew=1.1, label="all |eta| < 2.4")
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    # ---- c: where it sits in the fit: residual of the J/psi group rows by class, per window
    ax = fig.add_subplot(gs[:, 2])
    wins = ("n1.5", "n2.0", "n2.5", "frozen")
    xs = np.arange(len(wins)).astype(float)
    ax.axhline(0.0, color=INK2, lw=0.7)
    for lab, dp, col, dx in (("both muons in the same phi bin (22 rows)", 0, INK2, 0.0), ("mu- one phi bin above mu+ (22 rows)", 1, POS, -0.07), ("mu- one phi bin below mu+ (18 rows)", 11, NEG, 0.07)):
        val, err = [], []
        for w in wins:
            a = {k: np.array(v) for k, v in r["J"][w]["groups"].items()}
            sel = a["dphi_bin"] == dp
            wt = 1.0 / a["mean_row_error_GeV"][sel] ** 2
            val.append(1e3 * np.sum(wt * a["mean_data_minus_model_GeV"][sel]) / wt.sum())
            err.append(1e3 / np.sqrt(wt.sum()))
        ax.errorbar(xs + dx, val, yerr=err, fmt="o-", ms=6.0, color=col, mec=SURF, mew=0.8, lw=1.3, capsize=0, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(["1.5 sigma68", "2 sigma68", "2.5 sigma68", "frozen\n(2.95-3.25 GeV)"], fontsize=8.6)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylabel("J/psi group rows: data - fitted model  [MeV]")
    ax.set_title("c  In the fit: the window mean of the J/psi group rows, by class", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.set_ylim(-3.1, 4.6)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    fig.suptitle("In data the J/psi and psi(2S) masses depend on which charge sits at the larger phi; the Upsilon(1S) and the Z do not show it.  A response acting on the curvature cannot produce it.  "
                 "Probe; data readings are not results.", x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.875, bottom=0.115)
    fig.savefig(os.path.join(OUT, "charge_ordering.png"), dpi=160)
    print("wrote charge_ordering.png")


def moved():
    """Third figure: step two again with the J/psi muons' phi moved to the decay point (nd_vtx_run.py)."""
    pv = os.path.join(HERE, "nd_vtx_run.json")
    if not os.path.exists(pv):
        return
    v = json.load(open(pv, encoding="utf-8"))
    main_run = json.load(open(os.path.join(HERE, "nd_data_run.json"), encoding="utf-8"))["runs"]
    sums = json.load(open(os.path.join(HERE, "nd_data_vtx.json"), encoding="utf-8"))["sum_s_per_window"]
    kb = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    twelve = {n: (kb["theta"][i], kb["sigma"][i]) for i, n in enumerate(kb["names"])}
    BEF, AFT = "#eb6834", "#2a78d6"                                         # as stored / phi moved (validated pair)
    fig, axs = plt.subplots(2, 3, figsize=(16.6, 9.2))

    def plain(ax, axis="y"):
        ax.grid(axis=axis, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, which="both")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ---- a: residual of the J/psi group mean rows by the signed delta-phi class, the four variants at 2 sigma68
    ax = axs[0][0]
    cls = (("same_phi_bin", "both muons in the\nsame phi bin"), ("mu_minus_one_bin_above", "mu- one phi bin\nabove mu+"), ("mu_minus_one_bin_below", "mu- one phi bin\nbelow mu+"))
    var = (("same_n2.0", BEF, BEF, "as stored", -0.27), ("drop_n2.0", BEF, SURF, "as stored, pairs without a decay point dropped", -0.09),
           ("vtx_n2.0", AFT, SURF, "phi moved where possible, the other pairs kept", 0.09), ("vtxdrop_n2.0", AFT, AFT, "phi moved, pairs without a decay point dropped", 0.27))
    ax.axhline(0.0, color=INK2, lw=0.7)
    for tag, col, face, lab, dx in var:
        c = v["classes"][tag]
        ax.errorbar(np.arange(3) + dx, [c[k]["mean_residual_MeV"] for k, _ in cls], yerr=[c[k]["mean_residual_error_MeV"] for k, _ in cls], fmt="o", ms=7.0, color=col, mfc=face,
                    mec=col, mew=1.3, lw=1.2, capsize=0, label=lab)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([lab for _, lab in cls], fontsize=8.6)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-2.5, 4.3)
    ax.set_ylabel("mean mass in the window, data - model  [MeV]")
    ax.set_title("a  J/psi group rows, 2 sigma68: the residual by charge ordering", loc="left", color=INK)
    plain(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)

    # ---- b, c: chi2 of the J/psi group rows per window, as stored and moved
    wins = ("n1.5", "n2.0", "n2.5", "frozen")
    wlab = ("1.5 sigma68", "2 sigma68\n(main)", "2.5 sigma68", "frozen\nwindow")
    for ax, k, ttl in ((axs[0][1], 1, "b  chi2 of the J/psi group MEAN rows: closes after the move"), (axs[0][2], 2, "c  chi2 of the J/psi group VARIANCE rows: does not close")):
        b = [main_run[w]["chi2"][1][k] for w in wins]
        a = [v["runs"]["vtxdrop_" + w]["chi2"][1][k] for w in wins]
        nrow = v["runs"]["vtxdrop_n2.0"]["group_rows_used"][1]
        ax.axhline(nrow, color=INK, lw=1.0, ls=(0, (4, 3)))
        ax.text(3.45, nrow * 1.07, "number of rows after the move (%d)" % nrow, ha="right", va="bottom", fontsize=8.0, color=INK2)
        for x, (yb, ya) in enumerate(zip(b, a)):
            ax.plot([x, x], [yb, ya], color=GRID, lw=2.0, zorder=1)
            close = abs(np.log10(yb / ya)) < 0.10                               # the two labels would touch: one above its point, one below
            for val, other in ((yb, ya), (ya, yb)):
                y, va = val, (("bottom" if val > other else "top") if close else "center")
                if abs(np.log10(val / nrow)) < 0.06:                            # the label would sit on the dashed line: put it under the line
                    y, va = min(val, nrow) / 1.07, "top"
                ax.text(x + 0.10, y, "%.0f" % val, fontsize=8.2, color=INK2, va=va)
        ax.plot(range(4), b, "o", ms=8.0, color=BEF, mec=SURF, mew=0.9, zorder=3, label="as stored")
        ax.plot(range(4), a, "o", ms=8.0, color=AFT, mec=SURF, mew=0.9, zorder=3, label="phi moved, pairs without a decay point dropped")
        ax.set_yscale("log")
        ax.set_ylim(25.0, 4000.0)
        ax.set_xlim(-0.5, 3.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(wlab, fontsize=8.6)
        ax.set_ylabel("chi2 of the rows  (log scale)")
        ax.set_title(ttl, loc="left", color=INK)
        plain(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    c0, c1 = v["classes"]["same_n2.0"], v["classes"]["vtxdrop_n2.0"]
    axs[0][2].text(0.03, 0.26, "variance in the window, data / model, at 2 sigma68\n"
                                "mu- one bin above mu+:  %.3f as stored,  %.3f moved\n"
                                "mu- one bin below mu+:  %.3f as stored,  %.3f moved\n"
                                "same phi bin:  %.3f as stored,  %.3f moved"
                   % (c0["mu_minus_one_bin_above"]["variance_data_over_model"], c1["mu_minus_one_bin_above"]["variance_data_over_model"],
                      c0["mu_minus_one_bin_below"]["variance_data_over_model"], c1["mu_minus_one_bin_below"]["variance_data_over_model"],
                      c0["same_phi_bin"]["variance_data_over_model"], c1["same_phi_bin"]["variance_data_over_model"]),
                   transform=axs[0][2].transAxes, ha="left", va="bottom", fontsize=8.0, color=INK2)

    # ---- d, e, f: scale, K, L per eta bin, as stored and moved, at 2 sigma68
    for ax, (name, a0, f, ylab, (k0, k1)) in zip(axs[1], PANELS):
        ref = np.where(INNER, twelve[k0][0], twelve[k1][0]) * f
        err = np.where(INNER, twelve[k0][1], twelve[k1][1]) * f
        ax.fill_between(EDGES, np.r_[ref - err, (ref - err)[-1]], np.r_[ref + err, (ref + err)[-1]], step="post", color=BAND, lw=0, zorder=0)
        ax.step(EDGES, np.r_[ref, ref[-1]], where="post", color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
        for r, col, dx, lab in ((main_run["n2.0"], BEF, -0.07, "as stored"), (v["runs"]["vtxdrop_n2.0"], AFT, 0.07, "phi moved, pairs without a decay point dropped")):
            ax.errorbar(CEN + dx, f * np.array(r["est"][a0:a0 + 8]), yerr=f * np.array(r["sd"][a0:a0 + 8]), fmt="o", ms=6.2, color=col, mec=SURF, mew=0.8, lw=1.4, capsize=0, zorder=4, label=lab)
        ax.set_ylabel(ylab)
        tidy(ax)
    r0, r1 = main_run["n2.0"], v["runs"]["vtxdrop_n2.0"]
    far = float(np.max(np.abs((np.array(r1["est"][0:8]) - np.array(r0["est"][0:8])) / np.array(r0["sd"][0:8]))))
    axs[1][0].set_ylim(0.66, 1.52)                                          # head room for the legend above every point and band
    axs[1][0].set_title("d  Mass scale per eta bin: unchanged (within %.2f of its error)" % far, loc="left", color=INK)
    axs[1][1].set_title("e  Stretch of the resolution, K: lower for |eta| < 1.2", loc="left", color=INK)
    axs[1][2].set_title("f  Energy loss, L: the outer bins move towards zero", loc="left", color=INK)
    h = [plt.Line2D([], [], marker="o", ms=6.2, color=BEF, mec=SURF, mew=0.8, lw=0, label="as stored"),
         plt.Line2D([], [], marker="o", ms=6.2, color=AFT, mec=SURF, mew=0.8, lw=0, label="phi moved, pairs without a decay point dropped"),
         plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 3)), label="twelve-parameter fit (kbase3), band = its error")]
    axs[1][0].legend(handles=h, loc="upper center", frameon=False, fontsize=8.0)
    share = 1.0 - sums["_drop"][2] / sums["_same"][2]
    fig.suptitle("Step two on data again, with each J/psi muon's phi moved to the dimuon decay point (from the two impact parameters, B = 3.8 T, nothing fitted): the mean rows close, the variance rows do not.\n"
                 "Pairs without a decay point (%.0f%% of the J/psi pairs in the 2 sigma68 windows) cannot be moved.  The Z's data, the model and the priors are unchanged.  Probe; data readings are not results." % (100 * share),
                 x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.905, bottom=0.065, wspace=0.22, hspace=0.33)
    fig.savefig(os.path.join(OUT, "moved_phi_rerun.png"), dpi=160)
    print("wrote moved_phi_rerun.png")


if __name__ == "__main__":
    main()
    if not TAG:
        ordering()
        moved()
