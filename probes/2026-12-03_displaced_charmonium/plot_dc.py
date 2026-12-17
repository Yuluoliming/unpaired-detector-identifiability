# -*- coding: utf-8 -*-
"""Figure of the direct test: displaced decays make the charge-ordering split of the charmonium mass (probe).

Reads dc_origin.json only.  usage: python -B plot_dc.py -> figures/2026-12-03_displaced_charmonium/displaced_decays.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_displaced_charmonium")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BEF, AFT = "#eb6834", "#2a78d6"                     # before / after the correction (validated pair)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
M0 = {"J/psi": 3.0969, "psi(2S)": 3.6861, "Upsilon(1S)": 9.4603, "Z": 91.1876}


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    o = json.load(open(os.path.join(HERE, "dc_origin.json"), encoding="utf-8"))
    J = o["J/psi"]
    fig, axs = plt.subplots(2, 3, figsize=(16.6, 9.4))
    # ---- a: the decay-length significance
    ax = axs[0, 0]
    for name, col, lab in (("Upsilon(1S)", INK2, "Upsilon(1S): prompt only"), ("J/psi", AFT, "J/psi")):
        h = o[name]["L_over_sigma"]
        e, c = np.array(h["edges"]), np.array(h["counts"], float)
        c = c / c.sum()
        ax.step(e, np.r_[c, c[-1]], where="post", color=col, lw=1.5, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(-20, 60)
    ax.set_ylim(2e-6, 0.5)
    ax.set_xlabel("decay length along the flight / its error")
    ax.set_ylabel("share of the pairs per 0.5")
    ax.set_title("a  Where the pair decays: the J/psi has a long tail on the flight side", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8.4)
    ax.text(0.97, 0.70, "J/psi: %.0f%% of the pairs beyond 5\nUpsilon(1S): %.1f%%" % (100 * J["barrel_classes_wide"]["displaced"]["share_of_the_window"], 100 * o["Upsilon(1S)"]["barrel_classes_wide"]["displaced"]["share_of_the_window"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color=INK2)
    # ---- b: the two orderings' spectra, relative difference, before and after
    ax = axs[0, 1]
    sp = J["barrel_spectra"]
    e = np.array(sp["edges"])
    cen = 0.5 * (e[:-1] + e[1:])
    ax.axhline(0.0, color=INK2, lw=0.7)
    for key, col, lab, dx in (("before", BEF, "directions as stored", -0.0004), ("after", AFT, "phi moved to the decay point", 0.0004)):
        p, n = np.array(sp[key + "_positive"], float), np.array(sp[key + "_negative"], float)
        fp, fn = p / p.sum(), n / n.sum()
        rel = (fp - fn) / (0.5 * (fp + fn))
        err = np.sqrt(1.0 / np.maximum(p, 1.0) + 1.0 / np.maximum(n, 1.0))
        ax.errorbar(cen + dx, rel, yerr=err, fmt="o", ms=3.4, color=col, mec=SURF, mew=0.4, lw=0.8, capsize=0, label=lab)
    ax.set_xlabel("dimuon mass  [GeV]")
    ax.set_ylabel("(mu- at larger phi  -  mu- at smaller phi) / mean")
    ax.set_title("b  J/psi, |eta| < 1.2: the two charge orderings' mass spectra, compared", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8.4)
    w = J["barrel"]["wide_with_a_decay_point"]
    ax.set_ylim(-0.40, 0.52)                                     # room under the points for the note
    ax.text(0.02, 0.03, "After: the means agree (%+.2f ± %.2f MeV), the widths do not:\n"
                        "variance(mu- at larger phi) / variance(mu- at smaller phi) = %.2f before, %.2f after."
            % (w["after"]["S_MeV"], w["after"]["error_MeV"], w["before"]["variance_ratio_positive_over_negative"], w["after"]["variance_ratio_positive_over_negative"]),
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color=INK2)
    # ---- c: four resonances, before and after
    ax = axs[0, 2]
    names = ("J/psi", "psi(2S)", "Upsilon(1S)", "Z")
    ys = np.arange(len(names))[::-1].astype(float)
    ax.axvline(0.0, color=INK2, lw=0.7)
    for y, nme in zip(ys, names):
        reg = "all_eta" if nme == "Z" else "barrel"
        w = o[nme][reg]["wide_with_a_decay_point"]
        for key, col, dy in (("before", BEF, 0.14), ("after", AFT, -0.14)):
            s = w[key]
            ax.errorbar([s["S_MeV"] / M0[nme]], [y + dy], xerr=[s["error_MeV"] / M0[nme]], fmt="o", ms=6.0, color=col, mec=SURF, mew=0.8, lw=1.3, capsize=0)
            ax.text(0.30, y + dy, "%s  %+.2f ± %.2f MeV" % (key, s["S_MeV"], s["error_MeV"]), fontsize=8.0, color=INK2, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(-2.0, 1.7)
    ax.set_xlabel("mass(mu- at larger phi) - mass(mu- at smaller phi), over the mass  [10$^{-3}$]")
    ax.set_title("c  The split, pairs with a decay point (Z: all eta; others |eta| < 1.2)", loc="left", color=INK)
    tidy(ax, "x")
    # ---- d: bins of the measured decay length
    ax = axs[1, 0]
    lb = J["barrel_L_bins_wide"]
    xs = np.arange(len(lb)).astype(float)
    ax.axhline(0.0, color=INK2, lw=0.7)
    ax.errorbar(xs - 0.12, [v["before"]["S_MeV"] for v in lb], yerr=[v["before"]["error_MeV"] for v in lb], fmt="o-", ms=6.0, color=BEF, mec=SURF, mew=0.8, lw=1.3, label="as stored")
    ax.errorbar(xs + 0.12, [v["after"]["S_MeV"] for v in lb], yerr=[v["after"]["error_MeV"] for v in lb], fmt="o-", ms=6.0, color=AFT, mec=SURF, mew=0.8, lw=1.3, label="phi moved to the decay point")
    ax.plot(xs, [v["split_of_the_correction_MeV"] for v in lb], "D--", ms=5.0, color=INK2, mfc=SURF, mew=1.1, lw=1.0, label="what the correction itself takes out")
    ax.set_xticks(xs)
    ax.set_xticklabels(["%.2f-%.2f" % tuple(v["L_cm"]) for v in lb], fontsize=8.4)
    ax.set_xlabel("measured decay length along the flight  [cm]")
    ax.set_ylabel("split between the orderings  [MeV]")
    ax.set_title("d  J/psi in classes of the MEASURED decay length: the classes are not clean", loc="left", color=INK)
    tidy(ax)
    ax.set_ylim(-19.5, 21.0)
    ax.legend(loc="lower left", frameon=False, fontsize=8.2)
    ax.text(0.99, 0.97, "Sorting by a measured length also sorts by the mass error,\nwith opposite sign for the two orderings (seen in the prompt\nUpsilon too): a prompt-like selection would not remove the split.",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.0, color=INK2)
    # ---- e, f: what the correction does to the J/psi's mean and variance, by the outermost muon's |eta|
    imp = J["by_outer_eta"]
    xs = np.arange(len(imp)).astype(float)
    labs = ["%.1f-%.1f" % tuple(v["outer_abs_eta"]) for v in imp]
    ax = axs[1, 1]
    ax.axhline(0.0, color=INK2, lw=0.7)
    ax.plot(xs - 0.08, [1e3 * (v["wide_after"]["mean_GeV"] - v["wide_before"]["mean_GeV"]) for v in imp], "o", ms=7.0, color=INK, mfc=INK, label="window 2.95-3.25 GeV")
    ax.plot(xs + 0.08, [1e3 * (v["narrow_after"]["mean_GeV"] - v["narrow_before"]["mean_GeV"]) for v in imp], "o", ms=7.0, color=INK, mfc=SURF, mew=1.2, label="window m0 ± 60 MeV")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.5, len(imp) - 0.5)
    ax.set_ylim(-0.1, 1.15)
    ax.set_xlabel("|eta| of the outermost muon")
    ax.set_ylabel("mean mass, after - before  [MeV]")
    ax.set_title("e  J/psi, both orderings together: the mean mass moves up", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    ax = axs[1, 2]
    ax.axhline(1.0, color=INK2, lw=0.7)
    ax.plot(xs - 0.08, [v["wide_after"]["variance_GeV2"] / v["wide_before"]["variance_GeV2"] for v in imp], "o", ms=7.0, color=INK, mfc=INK, label="window 2.95-3.25 GeV")
    ax.plot(xs + 0.08, [v["narrow_after"]["variance_GeV2"] / v["narrow_before"]["variance_GeV2"] for v in imp], "o", ms=7.0, color=INK, mfc=SURF, mew=1.2, label="window m0 ± 60 MeV")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.5, len(imp) - 0.5)
    ax.set_ylim(0.962, 1.006)
    ax.set_xlabel("|eta| of the outermost muon")
    ax.set_ylabel("variance of the mass in the window, after / before")
    ax.set_title("f  J/psi, both orderings together: the peak gets narrower in the barrel", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=8.2)
    fig.suptitle("Displaced decays make the charge-ordering split of the mean mass: a third of the J/psi candidates decay millimetres from the beam line, and the stored muon directions are those at the beam line.\n"
                 "Moving phi to the decay point (B = 3.8 T, nothing fitted) removes it.  A difference of the widths between the two orderings stays.  Probe; data only.",
                 x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.905, bottom=0.07, wspace=0.24, hspace=0.30)
    fig.savefig(os.path.join(OUT, "displaced_decays.png"), dpi=160)
    print("wrote displaced_decays.png")


def width():
    """Second figure: the width difference between the two charge orderings against the pair's geometry (dc_width.py)."""
    pm, ps = os.path.join(HERE, "dc_width.json"), os.path.join(HERE, "dc_width_stored.json")
    if not os.path.exists(pm):
        return
    o = json.load(open(pm, encoding="utf-8"))
    st = json.load(open(ps, encoding="utf-8")) if os.path.exists(ps) else None
    KB = o["KB_GeV_per_cm"]
    form = lambda rp, w: ((1.0 + KB * rp * w) / (1.0 - KB * rp * w)) ** 2
    ww = np.linspace(0.0, 0.72, 200)
    fig, axs = plt.subplots(1, 3, figsize=(16.6, 5.6))

    # ---- a: data
    ax = axs[0]
    J, U = o["J/psi"], o["Upsilon(1S)"]["far_high_band"]
    rp, er = J["fits"]["one_parameter"]["r_p_cm"], J["fits"]["one_parameter"]["r_p_error_cm"]
    ax.axhline(1.0, color=INK2, lw=0.7)
    ax.plot(ww, form(rp, ww), color=AFT, lw=1.6, zorder=2, label="one number fitted to the ten J/psi points: lever arm %.1f ± %.1f cm" % (rp, er))
    for lo, face, lab in ((0.0, AFT, "J/psi, outermost |eta| < 0.6"), (0.6, SURF, "J/psi, outermost |eta| 0.6-1.2")):
        p = [q for q in J["points"] if q["outer_abs_eta"][0] == lo]
        ax.errorbar([q["mean_abs_w"] for q in p], [q["R"] for q in p], yerr=[q["R_error"] for q in p], fmt="o", ms=6.8, color=AFT, mfc=face, mec=AFT, mew=1.3, lw=1.2, capsize=0, zorder=4, label=lab)
    ax.errorbar([q["mean_abs_w"] for q in U["points"]], [q["R"] for q in U["points"]], yerr=[q["R_error"] for q in U["points"]], fmt="D", ms=6.4, color=INK, mec=SURF, mew=0.8, lw=1.2, capsize=0, zorder=5,
                label="Upsilon(1S), |eta| < 1.2: not used in the fit")
    ax.set_xlim(0.0, 0.72)
    ax.set_ylim(0.93, 1.56)
    ax.set_xlabel("|w| = (pT1 + pT2) |sin(phi- - phi+)| / m0$^2$  [1/GeV]     (0: the pair opens in eta only)")
    ax.set_ylabel("(core width, mu- at larger phi / mu- at smaller phi)$^2$")
    ax.set_title("a  Data: the width difference grows with the share of the opening in phi", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)

    # ---- b: the known answers
    ax = axs[1]
    ax.axhline(1.0, color=INK2, lw=0.7)
    for key, col, face in (("KW1", INK, INK), ("KW2", INK2, SURF)):
        k = o["known_answers"][key]
        inj, f = k["injected_r_p_cm"], k["fits"]["one_parameter"]
        if inj > 0:
            ax.plot(ww, form(inj, ww), color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.errorbar([q["mean_abs_w"] for q in k["points"]], [q["R"] for q in k["points"]], yerr=[q["R_error"] for q in k["points"]], fmt="o", ms=6.0, color=col, mfc=face, mec=col, mew=1.2, lw=1.1, capsize=0,
                    zorder=4, label="toy, %.0f cm put in: %.2f ± %.2f cm read back" % (inj, f["r_p_cm"], f["r_p_error_cm"]))
    ax.set_xlim(0.0, 0.72)
    ax.set_ylim(0.93, 1.56)
    ax.set_xlabel("|w|  [1/GeV]")
    ax.set_ylabel("(core width ratio)$^2$")
    ax.set_title("b  Known answers: toys on the data's own kinematics", loc="left", color=INK)
    tidy(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax.text(0.03, 0.80, "dashed: the curve for the lever arm that was put in", transform=ax.transAxes, fontsize=8.0, color=INK2, va="top")

    # ---- c: the lever arm, each way it was read
    ax = axs[2]
    rows = [("J/psi, phi moved to the decay point (main)", J["fits"]["one_parameter"], AFT, "o"),
            ("  outermost |eta| < 0.6", J["fits_per_eta_class"][0]["one_parameter"], AFT, "o"),
            ("  outermost |eta| 0.6-1.2", J["fits_per_eta_class"][1]["one_parameter"], AFT, "o"),
            ("Upsilon(1S), far high band", o["Upsilon(1S)"]["far_high_band"]["fits"]["one_parameter"], INK, "D"),
            ("Upsilon(1S), near high band", o["Upsilon(1S)"]["near_high_band"]["fits"]["one_parameter"], INK, "D")]
    if st is not None:
        rows += [("J/psi, directions as stored", st["J/psi"]["fits"]["one_parameter"], BEF, "o"),
                 ("Upsilon(1S), directions as stored", st["Upsilon(1S)"]["far_high_band"]["fits"]["one_parameter"], INK2, "D")]
    ys = np.arange(len(rows))[::-1].astype(float)
    for r in (4.4, 7.3, 10.2):
        ax.axvline(r, color=GRID, lw=1.6, zorder=0)
    ax.text(7.3, -0.78, "pixel barrel layers: 4.4, 7.3, 10.2 cm", ha="center", va="center", fontsize=8.0, color=INK2)
    for y, (lab, f, col, mk) in zip(ys, rows):
        ax.errorbar([f["r_p_cm"]], [y], xerr=[f["r_p_error_cm"]], fmt=mk, ms=6.6, color=col, mec=SURF, mew=0.8, lw=1.3, capsize=0, zorder=4)
        ax.text(3.3, y + 0.20, lab.strip(), fontsize=8.4, color=INK, va="bottom", ha="left")      # the row's name sits above its point, inside the panel
        ax.text(15.3, y, "%.1f ± %.1f cm   chi2 %.1f / %d" % (f["r_p_cm"], f["r_p_error_cm"], f["chi2"], f["ndf"]), fontsize=8.0, color=INK2, va="center")
    ax.set_yticks([])
    ax.set_ylim(-1.1, len(rows) - 0.25)
    ax.set_xlim(3.0, 22.6)
    ax.set_xlabel("effective lever arm r_p  [cm]")
    ax.set_title("c  The lever arm, each way it was read", loc="left", color=INK)
    tidy(ax, "x")
    fig.suptitle("The J/psi peak is wider when the negative muon sits at the larger phi, by up to 19% in the core width.  The difference follows the pair's geometry as a correlation between the momentum error\n"
                 "and the stored direction would make it (stored phi = phi at radius r_p + q KB r_p / pT), with one lever arm for the J/psi and the Upsilon(1S).  Probe; data only; the cause is not verified in simulation.",
                 x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.83, bottom=0.115, wspace=0.26)
    fig.savefig(os.path.join(OUT, "width_by_ordering.png"), dpi=160)
    print("wrote width_by_ordering.png")


if __name__ == "__main__":
    main()
    width()
