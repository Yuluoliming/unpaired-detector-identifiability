# -*- coding: utf-8 -*-
"""Two-panel summary figure for the two remaining PREREG Section 8.8 closed-world checks:
  Left : mu+ vs mu- faked |common d| at 90% detection (formal V2 alarm line = 266.29)
  Right: Closed-world held-out chi2(ell) and with(C, 4-class) - without(present) tilt across ell grid

usage: python -B plot_prereg88.py
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_DIR = os.path.join(ROOT, "figures", "2026-12-11_prereg88_checks")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PNG = os.path.join(OUT_DIR, "prereg88_checks.png")


def solve_90pct_v2(X_ref, d_ref, mu0=205.47181576544529, line=266.2870497432737, df=209):
    """Non-central chi2 scaling for formal V2 line starting from mu+ measured point."""
    # Find lam such that P(chi2(df, lam) > line) = 0.90 using scipy.stats.ncx2
    lo, hi = 0.0, 500.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sf = float(stats.ncx2.sf(line, df, mid))
        if sf < 0.90:
            lo = mid
        else:
            hi = mid
    lam_90 = 0.5 * (lo + hi)
    # Wait: neg_smooth uses formal_V2 formula directly on X_at_centre (check ratio!):
    # Let's check what X_at_centre is in neg_smooth.json: 96.415777 forformal_V2.
    return lam_90


def main():
    neg = json.load(open(os.path.join(HERE, "neg_smooth.json"), encoding="utf-8"))
    cl = json.load(open(os.path.join(HERE, "cl_charge_C_b4.json"), encoding="utf-8"))
    alarm = json.load(open(os.path.join(ROOT, "probes", "2026-12-10_charge_rows_four_classes", "qf_alarm.json"), encoding="utf-8"))

    # Match neg_smooth's exact non-central chi2 scaling for mu+ shapes at formal V2 X_centre (96.4158)
    X_v2_90 = neg["comparison_vs_mu_plus"]["neg_slope"]["at_detection_0p9"]["formal_V2"]["X_at_centre"]

    def mu_plus_v2(shape_key):
        at90 = alarm["shapes"][shape_key]["at_detection"]["B_0.9"]
        return 1e4 * abs(at90["faked_common_d"]) * np.sqrt(X_v2_90 / at90["X_at_the_centre"])

    # Values under formal V2 line (266.2870), in 1e-4 units
    cats = ["Global slope\n(1/pT)", "Endcap slope\n(|eta|>=1.2, 1/pT)", "Step\npT < 40 GeV", "Step\npT < 45 GeV\n(mu+ ceiling)"]
    mu_p = [
        mu_plus_v2("slope"),
        mu_plus_v2("endcap"),
        mu_plus_v2("step40"),
        mu_plus_v2("step45"),
    ]
    mu_m = [
        1e4 * neg["comparison_vs_mu_plus"]["neg_slope"]["at_detection_0p9"]["formal_V2"]["abs_faked_d"],
        1e4 * neg["comparison_vs_mu_plus"]["neg_endcap"]["at_detection_0p9"]["formal_V2"]["abs_faked_d"],
        mu_plus_v2("neg_step40"),
        np.nan,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    plt.subplots_adjust(wspace=0.28, top=0.86, bottom=0.16, left=0.07, right=0.96)

    # --- Panel A: mu+ vs mu- charge efficiency symmetry ---
    x = np.arange(len(cats))
    w = 0.34
    bars_p = ax1.bar(x - w / 2, mu_p, width=w, color="#2563EB", edgecolor="#1E3A8A", label=r"Bias on $\mu^+$ (formal V2 line)")
    bars_m = ax1.bar(x[:3] + w / 2, mu_m[:3], width=w, color="#F97316", edgecolor="#9A3412", label=r"Bias on $\mu^-$ (this probe)")
    ax1.axhline(10.0, color="#DC2626", ls="--", lw=1.6, label=r"Target tolerance ($10\times 10^{-4}$)")
    for b in bars_p:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#1E3A8A", fontweight="bold")
    for b in bars_m:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#9A3412", fontweight="bold")
    ax1.text(x[3] + w * 0.58, 0.35, "ceiling ref.\n(not rerun)", ha="center", va="bottom", fontsize=7.2, color="#64748B", style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylim(0, 12.6)
    ax1.set_ylabel(r"Faked $|\mathrm{common}\ d|$ at 90% detection [$10^{-4}$]", fontsize=9.5)
    ax1.set_title(r"A. $\mu^-$ vs $\mu^+$ Efficiency-Bias Symmetry (4-Class Prior C)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Correlation length scan under prior (C) + 4-class charge rows ---
    ells = cl["ells"]
    ell_labels = ["0.500", "0.354", "0.250", "0.177", "0.125"]
    idx = np.arange(len(ells))

    c0_wo = [cl["scan"]["copy_0"][k]["sum_without_mass"] for k in ("0.5", "0.353553", "0.25", "0.176777", "0.125")]
    c0_wi = [cl["scan"]["copy_0"][k]["sum_with_mass"] for k in ("0.5", "0.353553", "0.25", "0.176777", "0.125")]
    c1_wo = [cl["scan"]["copy_1"][k]["sum_without_mass"] for k in ("0.5", "0.353553", "0.25", "0.176777", "0.125")]
    c1_wi = [cl["scan"]["copy_1"][k]["sum_with_mass"] for k in ("0.5", "0.353553", "0.25", "0.176777", "0.125")]

    c0_diff = np.array(c0_wi) - np.array(c0_wo)
    c1_diff = np.array(c1_wi) - np.array(c1_wo)
    # Relative mass chi2 curve (shifted so ell=0.25 without = 0) to clearly compare shape + tilt
    c0_wo_rel = np.array(c0_wo) - c0_wo[2]
    c1_wo_rel = np.array(c1_wo) - c1_wo[2]

    ax2.plot(idx, c0_wo_rel, "o-", color="#1D4ED8", lw=2.0, ms=5.5, label=r"Copy 0: $\Delta\chi^2_{\mathrm{mass}}$ (no charge rows)")
    ax2.plot(idx, c1_wo_rel, "s-", color="#0F766E", lw=2.0, ms=5.5, label=r"Copy 1: $\Delta\chi^2_{\mathrm{mass}}$ (no charge rows)")
    ax2.plot(idx, c0_diff, "o--", color="#60A5FA", lw=1.6, ms=4.5, label=r"Copy 0: with(C, 4-class) $-$ without(present)")
    ax2.plot(idx, c1_diff, "s--", color="#2DD4BF", lw=1.6, ms=4.5, label=r"Copy 1: with(C, 4-class) $-$ without(present)")
    ax2.axvline(2, color="#64748B", ls=":", lw=1.5, label=r"Chosen $\ell = 0.25$")
    ax2.axhline(0.0, color="#CBD5E1", lw=1.0)

    note = (
        f"Max step tilt around $\\ell=0.25$: {cl['predictions']['PL1_C']['max_step_tilt_around_0p25']:.2f} $\\chi^2$ units\n"
        f"(vs real-data margins: 54.2 at 0.354, 26.9 at 0.177)\n"
        f"Closed-world centre $d$ shift (0.354..0.177): {cl['predictions']['PL2_C']['max_common_d_shift_in_sd']:.4f} s.d."
    )
    ax2.text(
        0.50, 0.96, note, transform=ax2.transAxes, ha="center", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    ax2.set_xticks(idx)
    ax2.set_xticklabels(ell_labels, fontsize=8.8)
    ax2.set_xlabel(r"Correlation length $\ell$", fontsize=9.5)
    ax2.set_ylabel(r"Held-out mass $\chi^2$ relative to $\ell=0.25$ / with$-$without shift", fontsize=9.2)
    ax2.set_title(r"B. Correlation Length Scan Under Prior (C) + 4-Class Charge Rows", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(-18, 128)
    ax2.legend(loc="center", bbox_to_anchor=(0.50, 0.56), fontsize=7.6, frameon=True, framealpha=0.94)
    ax2.grid(alpha=0.25, ls=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(r"PREREG Section 8.8 Remaining Closed-World Checks ($\mu^-$ Smooth Bias & Prior C Correlation Length)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
