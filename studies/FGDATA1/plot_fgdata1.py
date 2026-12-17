# -*- coding: utf-8 -*-
"""Formal data stage FGDATA1 verdict & diagnostics figure (3 panels, 300 dpi):
  A: Real CMS charge-row alarm X_data = 397.21 (+ boundary controls) vs FGV1 V2 200-copy null & line 266.29
  B: Top-10 charge-row chi2 contributors (9/10 soft-lo pT < 30 GeV; triggers PREREG fallback)
  C: Formal 32-test G4 pulls (0/32 exceed +-3.906 joint threshold; max |pull| = 1.96)

usage: python -B plot_fgdata1.py
"""
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_DIR = os.path.join(ROOT, "figures", "2026-12-11_fgdata1")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PNG = os.path.join(OUT_DIR, "fgdata1_verdict.png")


def main():
    s2 = json.load(open(os.path.join(HERE, "S2_solve.json"), encoding="utf-8"))
    s9 = json.load(open(os.path.join(HERE, "S9_verdict.json"), encoding="utf-8"))
    fgv1 = json.load(open(os.path.join(ROOT, "studies", "FGV1", "S9_verdict.json"), encoding="utf-8"))

    # Collect all 200 V2 null X_charge points from FGV1 parts
    v2_x = []
    for p in sorted(glob.glob(os.path.join(ROOT, "studies", "FGV1", "parts", "v2_b*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        v2_x.extend(float(c["X_charge"]) for c in d["copies"])
    v2_x = np.asarray(v2_x, dtype=np.float64)
    line_v2 = float(fgv1["V2"]["charge_chi2_X"]["alarm_line"])
    mu_v2 = float(fgv1["V2"]["charge_chi2_X"]["mean"])

    fig = plt.figure(figsize=(15.5, 5.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.25], wspace=0.30, top=0.84, bottom=0.14, left=0.055, right=0.98)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # --- Panel A: Charge-row alarm vs V2 null ---
    ax1.hist(v2_x, bins=16, color="#93C5FD", edgecolor="#1D4ED8", alpha=0.88, label=f"FGV1 V2 null (200 copies, mean {mu_v2:.1f})")
    ax1.axvline(line_v2, color="#DC2626", ls="--", lw=1.8, label=f"Locked V2 alarm line ({line_v2:.2f})")
    x_data = float(s2["alarm_and_charge"]["X_data"])
    ax1.axvline(x_data, color="#991B1B", lw=2.5, label=f"CMS Data main ({x_data:.2f}) -> ALARM")
    ctrls = s2["boundary_controls"]
    ctrl_vals = [ctrls["P25"]["X_data"], ctrls["T10"]["X_data"], ctrls["T14"]["X_data"]]
    ax1.scatter(ctrl_vals, [29, 24, 19], color="#F97316", edgecolor="#7C2D12", s=46, zorder=5, label="Boundary controls (P25, T10, T14)")
    ax1.text(ctrl_vals[0] + 5, 29, "P25: 403.8", ha="left", va="center", fontsize=7.3, color="#7C2D12", fontweight="bold")
    ax1.text(ctrl_vals[1] - 7, 24, "T10: 390.3", ha="right", va="center", fontsize=7.3, color="#7C2D12", fontweight="bold")
    ax1.text(ctrl_vals[2] - 7, 19, "T14: 394.9", ha="right", va="center", fontsize=7.3, color="#7C2D12", fontweight="bold")
    ax1.set_xlim(145, 458)
    ax1.set_ylim(0, 39)
    ax1.set_xlabel(r"209-row Z charge statistic $X$ ($\chi^2_{\mathrm{charge}}$)", fontsize=9.2)
    ax1.set_ylabel("Simulated V2 null copies", fontsize=9.2)
    ax1.set_title("A. First Unblinding of Z Charge Rows (PREREG 8.8 Gate)", fontsize=10.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.93)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Top-10 charge row chi2 contributors ---
    top10 = s2["alarm_and_charge"]["top_10_charge_rows"]
    labels_b = [f"g({r['eta_pos_bin']},{r['eta_neg_bin']}) c{r['class_idx']}" for r in top10][::-1]
    vals_b = [r["chi2"] for r in top10][::-1]
    pulls_b = [r["pull"] for r in top10][::-1]
    cls_b = [r["class_idx"] for r in top10][::-1]
    cmap = {3: "#EF4444", 2: "#F97316", 0: "#3B82F6", 1: "#64748B"}
    colors_b = [cmap[c] for c in cls_b]

    yb = np.arange(len(vals_b))
    ax2.barh(yb, vals_b, color=colors_b, edgecolor="#1E293B", height=0.68)
    for yi, vv, pp in zip(yb, vals_b, pulls_b):
        ax2.text(vv + 0.45, yi, f"{vv:.1f} ({pp:+.1f}$\\sigma$)", va="center", ha="left", fontsize=7.5, color="#0F172A")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=8.0)
    ax2.set_xlim(0, 31.5)
    ax2.set_xlabel(r"Per-row $\chi^2_r$", fontsize=9.2)
    ax2.set_title("B. Top-10 Charge-Row Excess (9/10 Soft-$\\mu$ < 30 GeV)", fontsize=10.0, fontweight="bold", pad=10)
    p3 = mpatches.Patch(color="#EF4444", label="Class 3: soft lo, pair hi (8/10)")
    p2 = mpatches.Patch(color="#F97316", label="Class 2: soft lo, pair lo (1/10)")
    p0 = mpatches.Patch(color="#3B82F6", label="Class 0: soft hi, pair lo (1/10)")
    ax2.legend(handles=[p3, p2, p0], loc="lower right", fontsize=7.3, frameon=True, framealpha=0.94)
    ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --- Panel C: All 32 formal judged G4 pulls ---
    tests = s9["tests"]
    line_g4 = float(s9["line"])
    t_labels = []
    t_pulls = []
    t_stat_pulls = []
    t_colors = []
    for t in tests:
        reg = t["configuration"].split("|")[0]
        short_l = "comb" if t["label"].startswith("combined") else t["label"].replace("cell ", "c")
        sym = r"$\delta$" if t["quantity"] == "delta" else r"$s$"
        t_labels.append(f"{reg} {short_l} {sym}")
        t_pulls.append(t["pull"])
        t_stat_pulls.append(t["pull_stat_only"])
        is_comb = t["label"].startswith("combined")
        if reg == "psi2S":
            t_colors.append("#0F766E" if is_comb else "#5EEAD4")
        else:
            t_colors.append("#1D4ED8" if is_comb else "#93C5FD")

    yc = np.arange(len(t_pulls))[::-1]
    ax3.axvspan(-line_g4, line_g4, color="#F1F5F9", alpha=0.65, zorder=0)
    ax3.axvline(-line_g4, color="#DC2626", ls="--", lw=1.4, label=f"Joint G4 limit ($\\pm${line_g4:.3f})")
    ax3.axvline(line_g4, color="#DC2626", ls="--", lw=1.4)
    ax3.axvline(0.0, color="#64748B", lw=0.9)
    ax3.scatter(t_stat_pulls, yc, marker="o", s=16, facecolors="none", edgecolors="#64748B", linewidths=0.9, zorder=3, label="Stat-only pull")
    ax3.barh(yc, t_pulls, height=0.66, color=t_colors, edgecolor="#1E293B", linewidth=0.5, zorder=4)

    # Annotate top 2 extrema cleanly
    top_idx = int(np.argmax(np.abs(t_pulls)))
    ax3.text(t_pulls[top_idx] + 0.14, yc[top_idx], f"max +1.96", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    ax3.set_yticks(yc[::2])
    ax3.set_yticklabels([t_labels[i] for i in range(0, len(t_labels), 2)], fontsize=6.8)
    ax3.set_xlim(-4.35, 4.35)
    ax3.set_ylim(-5.5, 32.0)
    ax3.set_xlabel(r"Signed pull $(\hat{\theta} - \theta_{\mathrm{exp}}) / \sigma_{\mathrm{tot}}$", fontsize=9.2)
    ax3.set_title("C. Formal G4 Held-Out Tests (0/32 Exceed Limit; Fallback Active)", fontsize=10.0, fontweight="bold", pad=10)
    p_psi = mpatches.Patch(color="#0F766E", label=r"$\psi(2S)$ judged (dark=comb)")
    p_ups = mpatches.Patch(color="#1D4ED8", label=r"$\Upsilon(1S)$ judged (dark=comb)")
    h_old, l_old = ax3.get_legend_handles_labels()
    # Keep first line handle (limit) + stat scatter + patches
    ax3.legend(handles=[h_old[0], h_old[1], p_psi, p_ups], loc="lower left", fontsize=6.9, frameon=True, framealpha=0.94)
    ax3.grid(axis="x", alpha=0.25, ls=":")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(
        r"FGDATA1 Formal Data Unblinding: Z Charge Alarm Fires ($X=397.2 > 266.3$) $\rightarrow$ Fallback Passes G4 (0/32 Over Limit)",
        fontsize=11.8, fontweight="bold", y=0.95,
    )
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
