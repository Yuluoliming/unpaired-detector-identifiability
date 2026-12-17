# -*- coding: utf-8 -*-
"""Figures of the probe 2026-12-04_fullsim_direction_curvature (reads the stored json files only).
usage: python -B plot_fd.py -> ../../figures/2026-12-04_fullsim_direction_curvature/*.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_fullsim_direction_curvature")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN, VIOLET, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#9a5fd0", "#8a8984"
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
KB = 0.011392
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))


def fig_simulation():
    M, Pd = load("fd_measure.json"), load("fd_predict.json")
    tab = M["table"]
    cls = [([0.0, 0.6], BLUE, "o"), ([0.6, 1.2], ORANGE, "s"), ([1.2, 1.8], GREEN, "^"), ([1.8, 2.4], VIOLET, "D")]
    pick = lambda eta, pt: [m for m in tab if m["abs_eta"] == eta and m["pt"] == pt][0]
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})

    # (a) the correlation itself, two momentum bins
    a = ax[0]
    for pt, col, mk in (([8.0, 10.0], BLUE, "o"), ([30.0, 40.0], ORANGE, "s")):
        m = pick([0.0, 0.6], pt)
        x, y = 1e3 * np.array(m["profile_dc"]), 1e4 * np.array(m["profile_dphi_median"])
        xx = np.array([x.min(), x.max()])
        a.plot(xx, 1e4 * KB * m["r_p_cm"] * 1e-3 * xx + (y.mean() - 1e4 * KB * m["r_p_cm"] * 1e-3 * x.mean()), "-", color=col, lw=1.2)
        a.plot(x, y, mk, color=col, ms=4.5, mec=SURF, mew=0.6, zorder=3,
               label="pT %g–%g GeV: lever arm %.2f ± %.2f cm" % (pt[0], pt[1], m["r_p_cm"], m["r_p_error_cm"]))
    a.axhline(0.0, color=INK2, lw=0.6)
    a.axvline(0.0, color=INK2, lw=0.6)
    a.legend(loc="lower right", frameon=False, fontsize=8, handletextpad=0.3)
    a.annotate("each point: one sixteenth of the muons,\nordered in the curvature error", (0.03, 0.97), xycoords="axes fraction", va="top", fontsize=7.5, color=INK2)
    a.set_xlabel("curvature error  q (1/pT rec − 1/pT gen)   [10⁻³ / GeV]")
    a.set_ylabel("median direction error  φ rec − φ gen   [10⁻⁴ rad]")
    a.set_title("(a) full simulation, |η| < 0.6: the stored direction\nturns with the curvature error", loc="left", fontsize=9.5, color=INK)

    # (b) the lever arm against pT
    b = ax[1]
    e06 = sorted([m for m in tab if m["abs_eta"] == [0.0, 0.6]], key=lambda m: m["mean_pT_GeV"])
    px = [m["mean_pT_GeV"] for m in e06]
    b.fill_between(px, [m["envelope_eta0"][1] for m in e06], [m["envelope_eta0"][2] for m in e06], color=BAND, lw=0, zorder=1)
    b.annotate("grey band: back-of-envelope track fit,\nη = 0, written before the reading", (0.985, 0.985), xycoords="axes fraction", ha="right", va="top", fontsize=7.5, color=INK2)
    for eta, col, mk in cls:
        rows = sorted([m for m in tab if m["abs_eta"] == eta], key=lambda m: m["mean_pT_GeV"])
        x, y, e = (np.array([m[k] for m in rows]) for k in ("mean_pT_GeV", "r_p_cm", "r_p_error_cm"))
        b.errorbar(x, y, yerr=e, fmt=mk + "-", color=col, ms=4.5, lw=1.4, mec=SURF, mew=0.6, elinewidth=0.9, zorder=3, label="|η| %g–%g" % tuple(eta))
        b.annotate("|η| %g–%g" % tuple(eta), (x[-1], y[-1]), xytext=(6, {1.2: -11, 1.8: 3}.get(eta[0], -3)), textcoords="offset points", color=INK, fontsize=8)
    q = Pd["muons_of_the_data_pairs"]["pT_quantiles_GeV_5_25_50_75_95"]
    dcm = Pd["predictions"]["PP1"]["data_cm"]
    b.plot([q[0], q[4]], [dcm, dcm], "--", color=INK, lw=1.3, zorder=4)
    b.annotate("data, J/ψ pairs with |η| < 1.2:\none effective lever arm 12.1 ± 0.2 cm", (q[4], dcm), xytext=(34.0, 4.6), textcoords="data", fontsize=8, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=0, shrinkB=2))
    b.plot([q[0], q[4]], [0.0, 0.0], "-", color=MUTE, lw=2.2, zorder=4)
    b.annotate("kernel of the model: −0.03 ± 0.02 cm", (q[4], 0.0), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    b.set_xscale("log")
    b.set_xticks([6, 10, 20, 40, 80])
    b.set_xticklabels(["6", "10", "20", "40", "80"])
    b.set_xlim(5.5, 185)
    b.set_ylim(-2.5, 46)
    b.set_xlabel("generated pT of the muon   [GeV]")
    b.set_ylabel("lever arm  r_p = slope / KB   [cm]")
    b.legend(loc="upper left", frameon=False, fontsize=8, ncol=1, handlelength=1.6)
    b.set_title("(b) the lever arm, 11.6 million simulated muons;\ndashed and grey: the range of the data's J/ψ muons (5–95%)", loc="left", fontsize=9.5, color=INK)

    # (c) the ten points of the data against the simulation-driven prediction
    c = ax[2]
    rows = Pd["comparison"]["rows"]
    wgrid = np.linspace(0.0, 0.86, 200)
    shape = lambda rp, w: ((1.0 + KB * rp * w) / (1.0 - KB * rp * w)) ** 2
    toy_cm = Pd["predictions"]["PP1"]["toy_cm"]
    l1, = c.plot(wgrid, shape(dcm, wgrid), "-", color=INK, lw=1.2, zorder=2)
    l2, = c.plot(wgrid, shape(toy_cm, wgrid), "--", color=INK2, lw=1.1, zorder=2)
    c.axhline(1.0, color=INK2, lw=0.6)
    c.annotate("no effect", (0.30, 1.0), xytext=(0, 4), textcoords="offset points", ha="left", fontsize=8, color=INK2)
    handles = []
    for eta, col, mk in cls[:2]:
        rr = [r for r in rows if r["outer_abs_eta"] == eta]
        w = np.array([r["mean_abs_w_data"] for r in rr])
        h = c.errorbar(w, [r["R_data"] for r in rr], yerr=[r["R_data_error"] for r in rr], fmt=mk, color=col, ms=5.5, mec=SURF, mew=0.6, elinewidth=1.0, zorder=4)
        c.errorbar(w + 0.012, [r["R_toy"] for r in rr], yerr=[r["R_toy_error"] for r in rr], fmt=mk, color=col, ms=5.5, mfc=SURF, mew=1.2, elinewidth=1.0, zorder=3)
        handles.append((h, "data, outermost |η| %g–%g" % tuple(eta)))
    hopen, = c.plot([], [], "o", color=INK2, mfc=SURF, mew=1.2, ms=5.5)
    leg1 = c.legend([h for h, _ in handles] + [hopen], [t for _, t in handles] + ["open symbols: prediction from the simulation's\nmaps on the same pairs (shifted right for clarity)"],
                    loc="upper left", frameon=False, fontsize=8, handlelength=1.2)
    c.add_artist(leg1)
    c.legend([l1, l2], ["one lever arm, %.1f cm (fit to the data)" % dcm, "one lever arm, %.1f cm (fit to the prediction)" % toy_cm], loc="lower right",
             bbox_to_anchor=(1.0, 0.07), frameon=False, fontsize=8, handlelength=2.0)
    c.set_xlim(0.0, 0.9)
    c.set_ylim(0.95, 1.72)
    c.set_xlabel("|w| = (pT₁ + pT₂) |sin D| / m²   [1/GeV],   D = φ(μ⁻) − φ(μ⁺)")
    c.set_ylabel("variance of the mass, D > 0 over D < 0")
    c.set_title("(c) J/ψ in data: width by charge ordering; nothing fitted in the\nprediction (χ² %.1f over 10 points; without the effect %.0f)"
                % (Pd["predictions"]["PP2"]["chi2"], Pd["comparison"]["chi2_against_the_toy_without_the_effect"]), loc="left", fontsize=9.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    p = os.path.join(OUT, "direction_follows_curvature.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


def fig_forward():
    path = os.path.join(HERE, "fd_forward.json")
    if not os.path.exists(path):
        print("fd_forward.json not there yet")
        return
    D = load("fd_forward.json")
    F, R = D["forward"], D["refit"]
    names = [("off", "term off\n(model of record)"), ("sim", "term on,\nfields of record"), ("refit", "term on,\nrefitted")]
    get = lambda key: [F["off"], F["sim"], R["sim"]] if key is None else None
    runs = get(None)
    cl = [("same_phi_bin", "same φ bin", MUTE, "o"), ("mu_minus_one_bin_above", "μ⁻ one φ bin above (D > 0)", BLUE, "s"), ("mu_minus_one_bin_below", "μ⁻ one φ bin below (D < 0)", ORANGE, "^")]
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 9.0))
    ax = axs.ravel()
    x = np.arange(3)
    # (a) variance ratio by class
    a = ax[0]
    a.axhline(1.0, color=INK2, lw=0.7)
    for i, (key, lab, col, mk) in enumerate(cl):
        y = [r["classes"][key]["variance_data_over_model"] for r in runs]
        a.plot(x + 0.06 * (i - 1), y, mk + "-", color=col, ms=6, lw=1.4, mec=SURF, mew=0.6, label=lab)
        a.annotate("%.3f" % y[0], (x[0] + 0.06 * (i - 1), y[0]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK)
        a.annotate("%.3f" % y[2], (x[2] + 0.06 * (i - 1), y[2]), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK)
    a.set_xticks(x)
    a.set_xticklabels([n[1] for n in names])
    a.set_xlim(-0.55, 2.55)
    a.set_ylabel("window variance of the J/ψ group rows, data / model")
    a.legend(loc="lower center", frameon=False, fontsize=8)
    a.set_title("(a) width by charge ordering", loc="left", fontsize=9.5, color=INK)
    # (b) mean residual by class
    b = ax[1]
    b.axhline(0.0, color=INK2, lw=0.7)
    for i, (key, lab, col, mk) in enumerate(cl):
        y = [r["classes"][key]["mean_residual_MeV"] for r in runs]
        e = [r["classes"][key]["mean_residual_error_MeV"] for r in runs]
        b.errorbar(x + 0.06 * (i - 1), y, yerr=e, fmt=mk + "-", color=col, ms=6, lw=1.4, mec=SURF, mew=0.6, elinewidth=1.0)
    for j, r in enumerate(runs):
        b.annotate("above − below:\n%+.2f ± %.2f MeV" % (r["split_MeV"], r["split_error_MeV"]), (x[j], 0.975), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color=INK)
    b.set_ylim(-0.42, 0.46)
    b.set_xticks(x)
    b.set_xticklabels([n[1] for n in names])
    b.set_xlim(-0.55, 2.55)
    b.set_ylabel("window mean of the J/ψ group rows, data − model   [MeV]")
    b.set_title("(b) peak position by charge ordering", loc="left", fontsize=9.5, color=INK)
    # (c) chi2 of the group rows, by driver
    c = ax[2]
    labs = [("off", "term off", F["off"]["chi2"]), ("all", "all: every random\nerror turns it", R["all"]["chi2"]),
            ("sim", "sim: the kernel's part\nturns the direction", R["sim"]["chi2"]), ("weak", "weak: diluted by\nthe extra smearing", R["weak"]["chi2"])]
    yy = np.arange(len(labs))[::-1]
    h = 0.36
    c.barh(yy + h / 2 + 0.02, [l[2][2] for l in labs], height=h, color=BLUE, label="60 group variance rows")
    c.barh(yy - h / 2 - 0.02, [l[2][1] for l in labs], height=h, color=ORANGE, label="60 group mean rows")
    for y0, l in zip(yy, labs):
        c.annotate("%.0f" % l[2][2], (l[2][2], y0 + h / 2 + 0.02), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        c.annotate("%.0f" % l[2][1], (l[2][1], y0 - h / 2 - 0.02), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    c.axvline(60.0, color=INK2, lw=0.8, ls=":")
    c.annotate("number of rows (60)", (60.0, yy[0] + 0.62), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="center")
    c.set_yticks(yy)
    c.set_yticklabels([l[1] for l in labs])
    c.set_xlim(0, 1020)
    c.set_ylim(-0.7, len(labs) - 0.2)
    c.grid(axis="y", visible=False)
    c.set_xlabel("χ² of the J/ψ group rows after the refit (term off: the run of record)")
    c.legend(loc="lower right", frameon=False, fontsize=8)
    c.set_title("(c) how much of the non-closure the term removes, by driver", loc="left", fontsize=9.5, color=INK)
    # (d) the lever-arm scale the rows ask for
    d = ax[3]
    E = load("fd_class_by_eta.json")["classes"]
    groups = [("|eta| < 1.2, both", "both muons\n|η| < 1.2"), ("|eta| >= 1.2, outermost", "outermost muon\n|η| ≥ 1.2"), ("all rows", "all rows")]
    d.axhline(1.0, color=INK2, lw=0.8)
    for i, (key, lab, col, mk) in enumerate((("all", "all", ORANGE, "s"), ("sim", "sim", BLUE, "o"), ("weak", "weak", GREEN, "^"))):
        y = [E[g[0]]["lambda"][key][0] for g in groups]
        e = [E[g[0]]["lambda"][key][1] for g in groups]
        xx = np.arange(len(groups)) + 0.16 * (i - 1)
        d.errorbar(xx, y, yerr=e, fmt=mk, color=col, ms=6, mec=SURF, mew=0.6, elinewidth=1.1, label="driver \"%s\"" % lab)
        for xi, yi, ei in zip(xx, y, e):
            d.annotate("%.2f" % yi, (xi, yi + ei), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    d.annotate("1 = the lever arm of the full simulation", (0.02, 1.0), xycoords=("axes fraction", "data"), xytext=(0, -11), textcoords="offset points", fontsize=7.5, color=INK2)
    d.set_xticks(np.arange(len(groups)))
    d.set_xticklabels([g[1] for g in groups])
    d.set_xlim(-0.6, len(groups) - 0.4)
    d.set_ylim(0.6, 1.4)
    d.set_ylabel("lever-arm scale at which the width asymmetry closes")
    d.legend(loc="upper right", frameon=False, fontsize=8, ncol=3, handletextpad=0.2, columnspacing=1.0)
    d.set_title("(d) the size the rows ask for (precision-weighted; fields of record)", loc="left", fontsize=9.5, color=INK)
    fig.suptitle("The term \"the stored direction follows the momentum error\" put into the model: lever arm from the full simulation, nothing fitted\n"
                 "J/ψ group rows of step two on data (sandbox; (a) and (b): driver \"sim\")", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(w_pad=2.0, h_pad=2.0, rect=(0, 0, 1, 0.94))
    p = os.path.join(OUT, "forward_prediction.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


def fig_tenpoints():
    """The ten points of dc_width.py: data against the model chain with the term on (fd_tenpoints.json)."""
    T, Pd = load("fd_tenpoints.json"), load("fd_predict.json")
    D = T["data"]["points"]
    drivers = (("all", BLUE, "o", "every random momentum error turns it"), ("sim", ORANGE, "s", "only the kernel's own random part"),
               ("weak", GREEN, "^", "a smaller part than the kernel's"))
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.0, 0.92]})
    for i, (a, key, ttl) in enumerate(zip(ax[:2], ("chi2_inner_class", "chi2_outer_class"), ("(a) outermost muon |η| < 0.6", "(b) outermost muon |η| 0.6–1.2"))):
        sl = slice(5 * i, 5 * i + 5)
        off = T["model"]["off"]["points"][sl]
        a.plot([p["mean_abs_w"] for p in off], [p["R"] for p in off], "--", color=INK2, lw=1.1, label="model, term off (χ² %.0f)" % T["model"]["off"][key])
        for name, col, mk, lab in drivers:
            pts = T["model"][name]["points"][sl]
            a.plot([p["mean_abs_w"] for p in pts], [p["R"] for p in pts], "-", color=col, lw=1.6, marker=mk, ms=5.0, mec=SURF, mew=0.6,
                   label="model, %s (χ² %.1f)" % (lab, T["model"][name][key]))
        a.errorbar([p["mean_abs_w"] for p in D[sl]], [p["R"] for p in D[sl]], yerr=[p["R_error"] for p in D[sl]], fmt="o", color=INK, ms=4.8,
                   capsize=2.5, elinewidth=1.0, zorder=5, label="data")
        a.axhline(1.0, color=INK2, lw=0.6)
        a.set_xlim(0.0, 0.72)
        a.set_ylim(0.95, 1.76)
        a.set_xlabel("mean |w| of the class,   w = (pT₁ + pT₂) sin D / m²   [1/GeV]")
        a.set_ylabel("variance of the mass, D > 0 over D < 0")
        a.legend(loc="upper left", frameon=False, fontsize=7.8, handletextpad=0.4, title="χ² of the data's 5 points against the model", title_fontsize=7.8, alignment="left")
        a.set_title(ttl, loc="left", fontsize=9.5, color=INK)

    # (c) one number per source: the lever arm of the one-parameter form fitted to the ten points
    c = ax[2]
    one = lambda n: (T["model"][n]["fits"]["one_parameter"]["r_p_cm"], T["model"][n]["fits"]["one_parameter"]["r_p_error_cm"])
    toy = Pd["comparison"]["effective_lever_arm_cm"]["maps"]
    dat = (T["data"]["one_parameter"]["r_p_cm"], T["data"]["one_parameter"]["r_p_error_cm"])
    items = [("data", dat, INK, "o"), ("model chain: every random\nmomentum error turns it", one("all"), BLUE, "o"), ("model chain: only the\nkernel's own random part", one("sim"), ORANGE, "s"),
             ("model chain: a smaller part", one("weak"), GREEN, "^"), ("toy of fd_predict.py: Gaussian errors,\nno radiative tail, no extra smearing", tuple(toy), VIOLET, "D")]
    c.axvspan(dat[0] - dat[1], dat[0] + dat[1], color=BAND, zorder=0)
    for k, (lab, (v, e), col, mk) in enumerate(items):
        y = len(items) - 1 - k
        c.errorbar([v], [y], xerr=[e], fmt=mk, color=col, ms=6.5, mec=SURF, mew=0.6, elinewidth=1.2, capsize=3, zorder=4)
        c.annotate("%.2f ± %.2f cm" % (v, e), (v, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK)
    c.set_yticks(range(len(items)))
    c.set_yticklabels([it[0] for it in items][::-1], fontsize=8)
    c.set_ylim(-0.6, len(items) - 0.3)
    c.set_xlim(9.2, 14.8)
    c.grid(axis="y", visible=False)
    c.set_xlabel("one lever arm fitted to the ten points   [cm]")
    c.set_title("(c) the same statistic on every source", loc="left", fontsize=9.5, color=INK)
    c.annotate("term off: %.2f cm" % one("off")[0], (0.02, 0.02), xycoords="axes fraction", fontsize=8, color=INK2)
    fig.tight_layout(w_pad=2.0)
    p = os.path.join(OUT, "ten_points_on_the_model.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    which = sys.argv[1:] or ["simulation", "forward", "tenpoints"]
    if "tenpoints" in which:
        fig_tenpoints()
    if "simulation" in which:
        fig_simulation()
    if "forward" in which:
        fig_forward()
