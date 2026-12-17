# -*- coding: utf-8 -*-
"""Plot IDN-C2ST results vs IDN-S1 across all 130 IDN-B5 generators & 5 injections (English labels)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG_DIR = os.path.join(ROOT, "figures", "2026-12-11_idn_c2st")
os.makedirs(FIG_DIR, exist_ok=True)

d = json.load(open(os.path.join(HERE, "idn_c2st.json"), encoding="utf-8"))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
})

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]})

# --- Panel A: Group z_auc distributions (Paired vs Unpaired + Injections)
ax = axes[0]
groups = d["group_summary"]
labels, zs_list, colors, dets = [], [], [], []
for g in groups:
    tag = f"{g['arch']} ({'P' if g['training'].startswith('paired') else 'U'})"
    if g["training"] == "paired_nll":
        tag = f"{g['arch']} (P-NLL)"
    labels.append(tag)
    sub = [m["c2st"]["z_auc"] for m in d["models"] if m["arch"] == g["arch"] and m["training"] == g["training"]]
    zs_list.append(sub)
    colors.append("#2b6cb0" if g["training"].startswith("paired") else "#c53030")
    dets.append(f"{g['k_seen_single']}/{g['n']}")

ypos = np.arange(len(labels))
for i, (zs, col, det) in enumerate(zip(zs_list, colors, dets)):
    ax.scatter(zs, np.full(len(zs), i) + np.linspace(-0.15, 0.15, len(zs)), s=24, color=col, alpha=0.82, edgecolors="none")
    ax.plot(np.median(zs), i, marker="D", markersize=5.5, color="black", zorder=5)
    x_txt = max(max(zs) + 1.4, 5.2) if max(zs) > 4 else 5.2
    ax.text(x_txt, i, det, va="center", ha="left", fontsize=8, color=col, fontweight="bold")

# Add injections on top rows
inj_names = ["I1_narrow_corr", "I1b_narrow_corr09", "I2_charge", "I3_region", "I4_median"]
for j, iname in enumerate(inj_names):
    yy = len(groups) + 0.7 + j
    zv = d["injections"][iname]["z_auc"]
    ax.scatter([zv], [yy], s=42, color="#2f855a", marker="s", zorder=5)
    labels.append(iname)

all_y = list(ypos) + [len(groups) + 0.7 + j for j in range(len(inj_names))]
ax.set_yticks(all_y)
ax.set_yticklabels(labels)
ax.axhline(len(groups) - 0.15, color="#cbd5e0", lw=1.0, ls="-")
ax.axvline(d["thresholds"]["z_single_997"], color="#4a5568", lw=1.1, ls="--", label="99.7% single (2.75)")
ax.axvline(d["thresholds"]["z_bonf130_997"], color="#1a202c", lw=1.1, ls=":", label="99.7% Bonf-130 (4.07)")
ax.set_xlim(-4.5, 70)
ax.set_xlabel("Held-out C2ST $z_{\\mathrm{auc}}$")
ax.set_title("A. C2ST Separation by Group & Injection")
ax.legend(loc="lower right", frameon=True, framealpha=0.9)
ax.grid(axis="x", alpha=0.25)

# --- Panel B: IDN-S1 (16 observables) vs IDN-C2ST (MLP) complementarity
ax = axes[1]
for tr_filter, col, lab, mk in (
    (lambda m: m["training"].startswith("paired") and not m["idn_s1_seen"], "#2b6cb0", "Paired controls (0/60 C2ST)", "o"),
    (lambda m: m["arch"] == "mlp_s" and m["training"] == "paired" and m["idn_s1_seen"], "#3182ce", "Paired mlp_s seen by S1 (7/10)", "^"),
    (lambda m: m["training"] == "unpaired" and not m["idn_s1_seen"], "#c53030", "Unpaired wrong: S1 missed (68/69 C2ST)", "o"),
    (lambda m: m["training"] == "unpaired" and m["idn_s1_seen"], "#9b2c2c", "Unpaired wrong: S1 saw (1/1 C2ST)", "*"),
):
    pts = [m for m in d["models"] if tr_filter(m)]
    if pts:
        ax.scatter([m["idn_s1_max_abs"] for m in pts], [m["c2st"]["z_auc"] for m in pts],
                   c=col, label=lab, marker=mk, s=(90 if mk == "*" else 28), alpha=0.85, edgecolors="white", linewidths=0.3)

for iname in ("I1_narrow_corr", "I2_charge", "I3_region", "I4_median"):
    iv = d["injections"][iname]
    ax.scatter([iv["idn_s1_max_abs"]], [iv["z_auc"]], c="#2f855a", marker="s", s=45, zorder=6)
    ax.annotate(iname.split("_")[0], (iv["idn_s1_max_abs"], iv["z_auc"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color="#276749")

ax.axvline(4.618, color="#4a5568", lw=1.1, ls="--", label="IDN-S1 threshold (4.62)")
ax.axhline(d["thresholds"]["z_single_997"], color="#4a5568", lw=1.1, ls=":")
ax.set_xlabel("IDN-S1 max |z| (16 observables)")
ax.set_ylabel("IDN-C2ST $z_{\\mathrm{auc}}$ (14-feature MLP)")
ax.set_title("B. Complementarity: S1 vs C2ST (130 Models)")
ax.set_xlim(0.3, 10.8)
ax.set_ylim(-4.0, 62.0)
ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.3)
ax.grid(alpha=0.25)

# --- Panel C: Permutation importance on representative Unpaired models
ax = axes[2]
unp_groups = [g for g in groups if g["training"] == "unpaired"]
fkeys = ["mass", "angles_single", "pseudo_mass", "pair_kin", "pt_single"]
fnice = ["ln(m)", "Single η,φ", "Pseudo-mass", "Pair pT,y,acop", "Single ln(pT)"]
mat = np.array([[g["rep_perm_importance"][fk]["mean_dAUC"] for fk in fkeys] for g in unp_groups])
x = np.arange(len(fkeys))
w = 0.15
ucols = ["#742a2a", "#9b2c2c", "#c53030", "#e53e3e", "#f56565"]
for idx, (g, uc) in enumerate(zip(unp_groups, ucols)):
    ax.bar(x + (idx - 2) * w, mat[idx], width=w, color=uc, label=g["arch"])

ax.set_xticks(x)
ax.set_xticklabels(fnice, rotation=24, ha="right")
ax.set_ylabel("Permutation ΔAUC on Test Set")
ax.set_title("C. What Unpaired Models Leak (Perm. ΔAUC)")
ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
out_png = os.path.join(FIG_DIR, "idn_c2st_results.png")
fig.savefig(out_png, dpi=180)
print("Saved", out_png)
