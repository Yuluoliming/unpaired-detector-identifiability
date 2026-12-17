# -*- coding: utf-8 -*-
"""Plot FGV1 formal validation summary (pure CPU, reads S9_verdict.json + parts/)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FGV1 = os.path.join(ROOT, "studies", "FGV1")
OUT_PNG = os.path.join(ROOT, "figures", "2026-12-11_fgv1", "fgv1_validation_summary.png")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

V = json.load(open(os.path.join(FGV1, "S9_verdict.json"), encoding="utf-8"))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.grid": True,
    "grid.alpha": 0.25,
})

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: V2, V1, V5 pull RMS by group + common d
ax = axes[0]
groups = ["scale", "K", "L", "E", "O", "all_216", "common_d"]
glabels = ["Scale\n(8)", "K\n(8)", "L\n(8)", "E\n(96)", "O\n(96)", "All 216\n(pooled)", "Common d\n(side)"]
x = np.arange(len(groups))
w = 0.25
cols = {"V2": "#0072B2", "V1": "#009E73", "V5": "#D55E00"}
for idx, (wn, lab) in enumerate([("V2", "V2 Empty (e=254.3)"), ("V1", "V1 World M (e=261.8)"), ("V5", "V5 Inj+d (e=215.5)")]):
    vals = [V[wn]["pull_rms"][g] for g in groups]
    ax.bar(x + (idx - 1) * w, vals, width=w, color=cols[wn], label=lab, alpha=0.9)
ax.axhline(1.0, color="#222222", lw=1.1, ls="--", label="Expected RMS = 1.0")
ax.set_xticks(x)
ax.set_xticklabels(glabels, fontsize=8.5)
ax.set_ylim(0.75, 1.25)
ax.set_ylabel("200-Replica Pull RMS")
ax.set_title("(a) V2 / V1 / V5 Pull RMS (Gate e <= 311.2: All Pass)", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.9)

# Panel B: V4 (tail) detection breakdown across 14 monitored items vs V2 q99.7%
ax = axes[1]
v4 = V["V4"]
blk_names = ["Z_phi", "Z_mu", "Z_v", "J_phi", "J_mu", "J_v"]
blk_labels = ["Z phi", "Z mu", "Z var", "J/psi phi", "J/psi mu", "J/psi var"]
eta_labels = [f"|eta| b{i}" for i in range(8)]
all_labels = blk_labels + eta_labels + ["ANY >= 1\n(14 items)"]
all_fracs = (
    [v4["per_block_frac_q997"][b] for b in blk_names]
    + list(v4["per_eta_dK_frac_q997"])
    + [v4["v4_detect_frac_q997"]]
)
bar_cols = ["#4C72B0"] * 6 + ["#009E73"] * 8 + ["#B2182B"]
y = np.arange(len(all_labels))[::-1]
ax.barh(y, all_fracs, color=bar_cols, alpha=0.88, height=0.68)
ax.axvline(0.90, color="#222222", lw=1.2, ls="--", label="Target >= 0.90")
for yi, fv in zip(y, all_fracs):
    if fv >= 0.01:
        ax.text(fv + 0.015, yi, f"{fv:.2f}", va="center", fontsize=7.8, color="#222222")
ax.set_yticks(y)
ax.set_yticklabels(all_labels, fontsize=8)
ax.set_xlim(0.0, 1.15)
ax.set_xlabel("Fraction of 50 Replicas > V2 99.7% Quantile")
ax.set_title("(b) V4 J/psi Tail Detection: 50/50 (100%)", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper right", fontsize=8, frameon=True)

# Panel C: Charge-row alarm distribution (V2 null, V5 inj1, V6 3 efficiency shapes)
ax = axes[2]
v2_files = sorted(glob.glob(os.path.join(FGV1, "parts", "v2_b*.json")))
v5_files = sorted(glob.glob(os.path.join(FGV1, "parts", "v5_b*.json")))
x_v2 = [c["X_charge"] for f in v2_files for c in json.load(open(f, encoding="utf-8"))["copies"]]
x_v5 = [c["X_charge"] for f in v5_files for c in json.load(open(f, encoding="utf-8"))["copies"]]
v6_data = {}
for sh in ("slope", "endcap", "step40"):
    fs = sorted(glob.glob(os.path.join(FGV1, "parts", f"v6_{sh}_b*.json")))
    v6_data[sh] = [c["X_charge"] for f in fs for c in json.load(open(f, encoding="utf-8"))["copies"]]

series = [
    ("V2 Empty\n(FA 0/200)", x_v2, "#0072B2"),
    ("V5 Inj+d\n(1/200)", x_v5, "#56B4E9"),
    (f"V6 Slope\n({V['V6']['slope']['above_alarm']}/50 = {V['V6']['slope']['fraction']:.2f})", v6_data["slope"], "#E69F00"),
    (f"V6 Endcap\n({V['V6']['endcap']['above_alarm']}/50 = {V['V6']['endcap']['fraction']:.2f})", v6_data["endcap"], "#009E73"),
    (f"V6 Step40\n({V['V6']['step40']['above_alarm']}/50 = {V['V6']['step40']['fraction']:.2f})", v6_data["step40"], "#D55E00"),
]
pos = np.arange(len(series))
rng = np.random.default_rng(42)
for i, (_, vals, col) in enumerate(series):
    arr = np.asarray(vals, dtype=float)
    jit = rng.normal(0.0, 0.08, size=arr.size)
    ax.scatter(np.full(arr.size, i) + jit, arr, s=11, alpha=0.45, color=col, edgecolors="none")
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    ax.plot([i - 0.22, i + 0.22], [med, med], color="#111111", lw=2.0)
    ax.plot([i, i], [q25, q75], color="#111111", lw=1.4)
alarm = V["V2"]["charge_chi2_X"]["alarm_line"]
ax.axhline(alarm, color="#B2182B", lw=1.4, ls="--", label=f"Formal V2 alarm = {alarm:.2f}")
ax.set_xticks(pos)
ax.set_xticklabels([s[0] for s in series], fontsize=8.2)
ax.set_ylabel("X = chi2 of 209 Z charge rows")
ax.set_title("(c) Charge-Row Alarm & V6 Detection (vs 0.90 Target)", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", fontsize=8, frameon=True)

fig.suptitle("FGV1 Formal Closed-World Validation (V0-V6, Field Configuration under Prior C, N=200 / 50 Replicas)",
             fontsize=11.5, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT_PNG, dpi=150)
print(f"PLOT_OK: {OUT_PNG}")
