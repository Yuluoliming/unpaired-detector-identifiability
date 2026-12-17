# -*- coding: utf-8 -*-
"""Three figures for "move to the decay point, drop what cannot be moved" (probe; data readings are not results).

Figure 1  pass_fraction.png            (reads ds_pass.json; nothing is rerun)
    Which J/psi pairs lose a muon's global track, and how well the map in five variables follows it: the pass
    fraction against D = phi(mu-) - phi(mu+) for three ranges of 1/pT+ + 1/pT- (barrel, endcap), against eta of
    the positive muon, and for the three resonances with the J/psi map carried over.
Figure 2  step2_with_pass_weight.png   (reads ds_apply.json and nd_vtx_run.json; nothing is rerun)
    Step two on data under the settled rule: scale, K and L per eta bin without and with the model's pass weight,
    the range spanned by three control weights, the J/psi group rows by charge ordering, and K against the window.
Figure 3  closed_world_pass_weight.png (reads ds_toy.json and ds_toy_b.json; nothing is rerun)
    The closed world of ds_toy.py: four weightings of the model against the pairs the world keeps.
usage: python -B plot_ds.py [1|2|3] -> figures/2026-12-03_decay_point_selection/
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STEP2 = os.path.join(os.path.dirname(HERE), "2026-12-03_network_step2_data")
OUT = os.path.join(ROOT, "figures", "2026-12-03_decay_point_selection")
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


def curve(c, min_pairs):
    e = np.array(c["edges"], float)
    n, o, p = (np.array([np.nan if v is None else v for v in c[k]], float) for k in ("pairs", "observed", "predicted"))
    cen = 0.5 * (e[:-1] + e[1:])
    fin = (np.abs(e[:-1]) < 3.0) & (np.abs(e[1:]) < 3.0)             # the open-ended first and last bins are not drawn
    thin = n < min_pairs                                              # bins with too few pairs become gaps: lines break there
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.sqrt(np.clip(o * (1.0 - o), 0.0, None) / np.maximum(n, 1.0))
    o, p, err = (np.where(thin, np.nan, a) for a in (o, p, err))
    return cen[fin], o[fin], p[fin], err[fin], n[fin]


def figure_pass():
    R = json.load(open(os.path.join(HERE, "ds_pass.json"), encoding="utf-8"))
    fig, axs = plt.subplots(2, 2, figsize=(15.6, 10.2))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.885, bottom=0.07, hspace=0.30, wspace=0.16)
    srange = (("s_0.09_0.12", "0.09 to 0.12 / GeV  (both near 19 GeV)", BLUE), ("s_0.12_0.15", "0.12 to 0.15 / GeV", ORANGE), ("s_0.15_0.18", "0.15 to 0.18 / GeV  (both near 12 GeV)", GREEN))
    for ax, (cname, title) in zip(axs[0], (("both_abs_eta_0.0_0.6", "a  Both muons at |eta| < 0.6, |eta+ - eta-| < 0.15"), ("both_abs_eta_1.8_2.4", "b  Both muons at 1.8 < |eta| < 2.4, |eta+ - eta-| < 0.15"))):
        hs = []
        for sname, lab, col in srange:
            x, o, p, err, n = curve(R["figure_curves"]["%s|%s" % (cname, sname)], 200)
            ax.plot(x, p, color=col, lw=1.6, zorder=3)
            h = ax.errorbar(x, o, yerr=err, fmt="o", ms=3.6, color=col, mec=SURF, mew=0.5, lw=0.8, zorder=4, label=lab)
            hs.append(h)
        ax.axvline(0.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
        ax.set_xlim(-0.40, 0.40)
        ax.set_ylim(0.0, 1.04)
        ax.set_xlabel("D = phi(mu-) - phi(mu+)  [rad]")
        ax.set_ylabel("fraction of pairs with both global tracks")
        ax.set_title(title, loc="left")
        ax.text(-0.39, 0.035, "the two muons bend\ntowards each other", ha="left", va="bottom", fontsize=8.4, color=INK2, bbox=BOX)
        ax.text(0.39, 0.035, "the two muons bend\naway from each other", ha="right", va="bottom", fontsize=8.4, color=INK2, bbox=BOX)
        clean(ax)
        if ax is axs[0, 0]:
            ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 0.17), frameon=False, fontsize=8.4, title="1/pT+ + 1/pT-   (points: data, test half ; lines: the map)", title_fontsize=8.4)
    # ---- c: against eta of the positive muon
    ax = axs[1, 0]
    x, o, p, err, n = curve(R["closure_network"]["eta_plus_fine"], 1000)
    xb, ob, pb, _, _ = curve(R["closure_binned_table"]["eta_plus_fine"], 1000)
    ax.plot(xb, pb, color=ORANGE, lw=1.2, ls=(0, (5, 2)), zorder=2, label="binned table (cross-check)")
    ax.plot(x, p, color=BLUE, lw=1.6, zorder=3, label="the map (network, five inputs)")
    ax.errorbar(x, o, yerr=err, fmt="o", ms=3.4, color=INK, mec=SURF, mew=0.5, lw=0.8, zorder=4, label="data, test half, peak core")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(0.60, 0.96)
    ax.set_xlabel("eta of the positive muon")
    ax.set_ylabel("fraction of pairs with both global tracks")
    ax.set_title("c  Against eta: structure finer than the rows of the fit (0.6); largest gap of the map %.3f" % R["closure_network"]["eta_plus_fine"]["largest_abs_difference"], loc="left")
    ax.legend(loc="lower center", frameon=False, fontsize=8.4, ncol=3)
    clean(ax)
    # ---- d: the three resonances
    ax = axs[1, 1]
    series = (("J/psi (map trained here)", R["closure_network"]["D"], BLUE, 3000), ("psi(2S), wide window", R["other_resonances"]["psi(2S)"]["closure_D"], ORANGE, 300),
              ("Upsilon(1S), wide window", R["other_resonances"]["Upsilon(1S)"]["closure_D"], GREEN, 300))
    hs = []
    for lab, c, col, mp in series:
        x, o, p, err, n = curve(c, mp)
        ax.plot(x, p, color=col, lw=1.4, ls=(0, (5, 2)), zorder=3)
        hs.append(ax.errorbar(x, o, yerr=err, fmt="o", ms=3.6, color=col, mec=SURF, mew=0.5, lw=0.8, zorder=4, label=lab))
    ax.axvline(0.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("D = phi(mu-) - phi(mu+)  [rad]")
    ax.set_ylabel("fraction of pairs with both global tracks")
    ps, up = R["other_resonances"]["psi(2S)"]["signal_only"], R["other_resonances"]["Upsilon(1S)"]["wide"]["all_eta"]
    ax.set_title("d  The J/psi map carried to other resonances (dashed): it does not transfer", loc="left")
    ax.text(0.985, 0.04, "psi(2S), peak alone: observed %.3f, map %.3f\n(pairs bending towards each other: %.3f against %.3f)\nUpsilon(1S): observed %.3f, map %.3f"
            % (ps["all"]["observed"], ps["all"]["predicted"], ps["D_negative"]["observed"], ps["D_negative"]["predicted"], up["observed"], up["predicted"]),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.4, color=INK2, bbox=BOX)
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 0.20), frameon=False, fontsize=8.4, title="points: data ; dashed: the J/psi map", title_fontsize=8.4)
    clean(ax)
    so = R["signal_only_test"]
    fig.suptitle("Which J/psi pairs lose a muon's global track (and so cannot be moved to the decay point), and a map of the loss measured on data",
                 x=0.06, y=0.975, ha="left", fontsize=12.5, color=INK)
    fig.text(0.06, 0.935, "J/psi, softer muon above 8 GeV, harder above 13 GeV. Map: probability that both muons have a global track, as a function of D, 1/pT+, 1/pT-, eta+, eta-; trained on the even events of the peak core, "
             "tested on the odd ones.\nPeak alone, test half: observed %.4f, map %.4f. Each resonance lives on its own surface in these five variables (the mass fixes D given the rest), so a map trained on one is an extrapolation on another. Probe; not results."
             % (so["all"]["observed"], so["all"]["predicted"]), ha="left", va="top", fontsize=8.8, color=INK2)
    p = os.path.join(OUT, "pass_fraction.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(p)


def figure_fit():
    A = json.load(open(os.path.join(HERE, "ds_apply.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(STEP2, "nd_vtx_run.json"), encoding="utf-8"))
    R, Cl = A["runs"], A["classes"]
    est = lambda t: np.array(R[t]["est"])
    sd = lambda t: np.array(R[t]["sd"])
    ctl = np.stack([est("%s_n2.0" % c) for c in ("table", "wide", "share")])      # "smeared" is not a control: ds_toy.py shows it is biased
    fig, axs = plt.subplots(2, 3, figsize=(17.4, 9.8))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.855, bottom=0.075, hspace=0.33, wspace=0.20)
    for ax, (a, sc, ylab, title) in zip(axs[0], ((0, 1e3, "scale  [1e-3]", "a  Scale per eta bin"), (16, 1.0, "K (relative stretch of the resolution)", "b  Resolution stretch K per eta bin"),
                                                 (24, 1e3, "L  [MeV]", "c  Energy-loss term L per eta bin"))):
        lo, hi = sc * ctl[:, a:a + 8].min(axis=0), sc * ctl[:, a:a + 8].max(axis=0)
        for i in range(8):
            ax.fill_between([CEN[i] - 0.27, CEN[i] + 0.27], [lo[i]] * 2, [hi[i]] * 2, color=BAND, lw=0, zorder=1)
        hb = plt.Rectangle((0, 0), 1, 1, color=BAND, lw=0)
        h0 = ax.errorbar(CEN - 0.09, sc * est("noeps_n2.0")[a:a + 8], yerr=sc * sd("noeps_n2.0")[a:a + 8], fmt="s", ms=4.2, color=ORANGE, mec=SURF, mew=0.5, lw=0.9, zorder=3)
        h1 = ax.errorbar(CEN + 0.09, sc * est("eps_n2.0")[a:a + 8], yerr=sc * sd("eps_n2.0")[a:a + 8], fmt="o", ms=4.6, color=BLUE, mec=SURF, mew=0.5, lw=0.9, zorder=4)
        h2, = ax.plot(CEN + 0.21, sc * est("smeared_n2.0")[a:a + 8], "D", ms=3.6, mfc=SURF, mec=MUTE, mew=0.9, zorder=2)
        if a == 24:
            ax.axhline(0.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
        ax.set_xticks(EDGES)
        ax.set_xlim(-2.4, 2.4)
        ax.set_xlabel("eta of the muon")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        clean(ax)
        if a == 0:
            ax.set_ylim(top=ax.get_ylim()[1] + 0.30 * (ax.get_ylim()[1] - ax.get_ylim()[0]))        # room for the legend above the points
            ax.legend((h0, h1, hb, h2), ("model as it was (no loss of pairs)", "model x measured pass fraction, at the generated pT (main)",
                                         "range of three control weights", "weight at the pT after the kernel (biased; not a control)"), loc="upper center", frameon=False, fontsize=8.2)
    # ---- d, e: the J/psi group rows by charge ordering
    names = (("same_phi_bin", "both muons in the\nsame phi bin\n(both orderings)"), ("mu_minus_one_bin_above", "mu- one phi bin above\n(bending away\nfrom each other)"),
             ("mu_minus_one_bin_below", "mu- one phi bin below\n(bending towards\neach other)"))
    x = np.arange(3)
    ax = axs[1, 0]
    for off, tag, col, mk, lab in ((-0.09, "noeps_n2.0", ORANGE, "s", "model as it was"), (0.09, "eps_n2.0", BLUE, "o", "model weighted by the pass fraction")):
        ax.plot(x + off, [Cl[tag][k]["variance_data_over_model"] for k, _ in names], mk, ms=6.0, color=col, mec=SURF, mew=0.6, zorder=3, label=lab)
    ax.axhline(1.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in names], fontsize=8.2)
    ax.set_xlim(-0.5, 2.5)
    for i, (k, _) in enumerate(names):
        c = Cl["eps_n2.0"][k]
        last = i == len(names) - 1                                         # the last label goes above its points, inside the panel
        ax.annotate("%+.1f%%\nchi2 per row %.1f" % (100.0 * (c["variance_data_over_model"] - 1.0), c["chi2_variance_per_row"]), (i if last else i + 0.09, c["variance_data_over_model"]),
                    xytext=(0, 9) if last else (11, 0), textcoords="offset points", ha="center" if last else "left", va="bottom" if last else "center", fontsize=8.2, color=INK2)
    ax.set_ylim(0.925, 1.062)
    ax.set_ylabel("window variance, data / model (mean over the rows)")
    ax.set_title("d  J/psi group rows, variance, data over model: the weight changes nothing", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=8.4)
    ax.text(0.02, 0.04, "chi2 of the J/psi group variance rows: %.0f -> %.0f\n(%d rows)" % (R["noeps_n2.0"]["chi2"][1][2], R["eps_n2.0"]["chi2"][1][2], R["eps_n2.0"]["group_rows_used"][1]),
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.4, color=INK2, bbox=BOX)
    clean(ax)
    ax = axs[1, 1]
    for off, tag, col, mk in ((-0.09, "noeps_n2.0", ORANGE, "s"), (0.09, "eps_n2.0", BLUE, "o")):
        ax.errorbar(x + off, [Cl[tag][k]["mean_residual_MeV"] for k, _ in names], yerr=[Cl[tag][k]["mean_residual_error_MeV"] for k, _ in names], fmt=mk, ms=5.4, color=col, mec=SURF, mew=0.6, lw=0.9, zorder=3)
    ax.axhline(0.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in names], fontsize=8.2)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("window mean, data - model  [MeV]")
    ax.set_title("e  J/psi group rows, mean mass, data minus model: the split by ordering grows", loc="left")
    ax.text(0.02, 0.04, "chi2 of the J/psi group mean rows: %.1f -> %.1f\n(%d rows)" % (R["noeps_n2.0"]["chi2"][1][1], R["eps_n2.0"]["chi2"][1][1], R["eps_n2.0"]["group_rows_used"][1]),
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.4, color=INK2, bbox=BOX)
    clean(ax)
    # ---- f: K of the inner bins against the window
    ax = axs[1, 2]
    wn = ("n1.5", "n2.0", "n2.5", "frozen")
    inner = [2, 3, 4, 5]
    kin = lambda runs, t: float(np.array(runs[t]["est"])[16:24][inner].mean())
    ksd = lambda runs, t: float(np.sqrt(np.mean(np.array(runs[t]["sd"])[16:24][inner] ** 2)) / 2.0)
    xs = np.arange(4)
    ax.errorbar(xs - 0.06, [kin(S["runs"], "vtxdrop_" + w) for w in wn], yerr=[ksd(S["runs"], "vtxdrop_" + w) for w in wn], fmt="s", ms=5.0, color=ORANGE, mec=SURF, mew=0.6, lw=0.9, zorder=3,
                label="model as it was (sandbox of the decision)")
    ax.errorbar(xs + 0.06, [kin(R, "eps_" + w) for w in wn], yerr=[ksd(R, "eps_" + w) for w in wn], fmt="o", ms=5.4, color=BLUE, mec=SURF, mew=0.6, lw=0.9, zorder=4, label="model weighted by the pass fraction")
    ax.set_xticks(xs)
    ax.set_xticklabels(("1.5 sigma68", "2 sigma68\n(main)", "2.5 sigma68", "frozen\n(2.95 to 3.25 GeV)"), fontsize=8.4)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel("window of the J/psi group rows")
    ax.set_ylabel("K, mean of the four bins with |eta| < 1.2")
    ax.set_title("f  K against the window: still no plateau", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=8.4)
    clean(ax)
    m = A["model"]["eps"]
    fig.suptitle("Step two on data with the J/psi moved to the decay point and the unmovable pairs dropped: what the model's pass weight changes",
                 x=0.05, y=0.975, ha="left", fontsize=12.5, color=INK)
    fig.text(0.05, 0.945, "Data: J/psi pairs with both global tracks, phi moved to the decay point (1,873,172 pairs in the read range).\n"
             "Model weight: probability, measured on data, that a pair of the same generated kinematics keeps both global tracks (mean %.3f; pairs bending towards each other %.3f, away from each other %.3f).\n"
             "The model's share of pairs bending away from each other becomes %.3f (data, peak alone: %.3f). Controls: binned table, map trained on the wide window, one constant per ordering. "
             "Error bars: posterior errors. Probe; data readings are not results."
             % (m["mean_eps"], m["mean_eps_D_negative"], m["mean_eps_D_positive"], m["share_D_positive_after"], A["model"]["data_share_D_positive_kept"]), ha="left", va="top", fontsize=8.8, color=INK2)
    p = os.path.join(OUT, "step2_with_pass_weight.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(p)


def figure_toy():
    """Closed world: which application of the measured map reproduces the kept pairs (ds_toy.json, ds_toy_b.json)."""
    T1 = json.load(open(os.path.join(HERE, "ds_toy.json"), encoding="utf-8"))
    T2 = json.load(open(os.path.join(HERE, "ds_toy_b.json"), encoding="utf-8"))
    names = (("same_phi_bin", "both muons in the\nsame phi bin"), ("mu_minus_one_bin_above", "mu- one phi bin above\n(bending away\nfrom each other)"),
             ("mu_minus_one_bin_below", "mu- one phi bin below\n(bending towards\neach other)"))
    series = (("0", "no weight", MUTE, "s", -0.24), ("B", "measured map at the pT after the kernel", ORANGE, "D", -0.08),
              ("Bs", "the same, kinematics first put on the mass shell", GREEN, "^", 0.08), ("A", "measured map at the generated pT (used for the model)", BLUE, "o", 0.24))
    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.6))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.16, wspace=0.20)
    x = np.arange(3)
    for ax, (fld, efld, sc, ylab, title, line) in zip(axs, (("mean_minus_T_MeV", "error_MeV", 1.0, "mean mass in the window, weighting minus truth  [MeV]", "a  Mean mass of the J/psi group rows", 0.02),
                                                           ("variance_over_T_minus_1", "error", 100.0, "variance in the window, weighting over truth minus 1  [%]", "b  Variance of the J/psi group rows", 0.3))):
        ax.axhspan(-line, line, color=BAND, lw=0, zorder=1)
        ax.axhline(0.0, color=INK2, lw=0.7, ls=(0, (2, 3)), zorder=1)
        for key, lab, col, mk, off in series:
            v2 = [sc * T2["classes"][k][key][fld] for k, _ in names]
            e2 = [sc * T2["classes"][k][key][efld] for k, _ in names]
            ax.errorbar(x + off, v2, yerr=e2, fmt=mk, ms=6.2, color=col, mec=SURF, mew=0.6, lw=0.9, zorder=4, label=lab)
            if key in T1["classes"]["same_phi_bin"]:                      # the first run has no projected weighting
                ax.plot(x + off + 0.045, [sc * T1["classes"][k][key][fld] for k, _ in names], mk, ms=4.6, mfc=SURF, mec=col, mew=1.0, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in names], fontsize=8.4)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        clean(ax)
    c = T2["classes"]["mu_minus_one_bin_below"]
    axs[0].annotate("%+.2f MeV" % c["B"]["mean_minus_T_MeV"], (2 - 0.08, c["B"]["mean_minus_T_MeV"]), xytext=(16, -2), textcoords="offset points", ha="left", va="center", fontsize=8.2, color=INK2)
    axs[0].annotate("%+.3f MeV" % c["A"]["mean_minus_T_MeV"], (2 + 0.24, c["A"]["mean_minus_T_MeV"]), xytext=(0, -11), textcoords="offset points", ha="center", va="top", fontsize=8.2, color=INK2)
    axs[0].legend(loc="lower left", frameon=False, fontsize=8.4, title="filled: second run ; open: first run ; band: line of the known answer", title_fontsize=8.2)
    fig.suptitle("Closed world for the pass weight: the measured map reproduces the kept pairs when it is evaluated on the mass shell", x=0.07, y=0.975, ha="left", fontsize=12.0, color=INK)
    fig.text(0.07, 0.925, "World: the model's J/psi pairs; a pair is lost with a probability that depends on the generated kinematics only (the map measured on data, taken as the truth). Pseudo-data of the size of the data's\n"
             "training half are drawn, a new map is fitted on their measured kinematics exactly as for the data, and four weightings of the model are compared with the pairs the world keeps (%d group rows).\n"
             "At a fixed configuration the measured mass varies only when both 1/pT scale together; the fitted map is unconstrained in that direction, and the mass itself is the statistic.  Probe; sandbox seeds."
             % T2["classes"]["all_group_rows"]["group_rows"], ha="left", va="top", fontsize=8.6, color=INK2)
    p = os.path.join(OUT, "closed_world_pass_weight.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(p)


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which:
        figure_pass()
    if "2" in which:
        figure_fit()
    if "3" in which:
        figure_toy()
