"""Closure pass fraction vs pT, from the delivered v26 hist_validation.

Shows why this is not an efficiency curve: the 36 closure slices stop at 40 GeV,
and the pass pattern is driven by |eta|, not by pT.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
HV = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/closure_pass_vs_pt"

d = json.loads(HV.read_text(encoding="utf-8"))
rows = []
for reg, obj in d["regions"].items():
    for r in obj.get("rows", []):
        rows.append({
            "region": reg,
            "ieta": r["ieta"],
            "ipt": r["ipt"],
            "eta": r["abseta"],
            "pt": r["apt"],
            "ratio": r["ratio"],
            "pass": abs(r["ratio"] - 1.0) <= 0.10,
        })

def wilson(k, n, z=1.0):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

# group by pT bin
bins = {}
for r in rows:
    key = tuple(r["pt"])
    bins.setdefault(key, []).append(r)

labels = {
    (3.5, 5.0): "3.5–5",
    (5.0, 8.0): "5–8",
    (8.0, 15.0): "8–15",
    (15.0, 40.0): "15–40",
}

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8.6, 6.6), sharex=False,
    gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.22},
)

# --- top: pass fraction per pT bin ---
for key, rs in bins.items():
    n = len(rs)
    k = sum(r["pass"] for r in rs)
    x = float(np.sqrt(key[0] * key[1]))
    lo, hi = wilson(k, n)
    ax1.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt="o",
                 color="#1f4e79", ms=7, capsize=4, lw=1.2, zorder=5)
    ax1.annotate(f"{k}/{n}", (x, k / n), textcoords="offset points",
                 xytext=(7, 7), fontsize=9, color="#1f4e79")

ax1.axvspan(40, 110, color="0.92", zorder=0)
ax1.axvline(40, color="0.45", ls="--", lw=1.0)
ax1.text(46, 0.52, "no width anchor\n(only Z position)",
         fontsize=9, color="0.35", va="center")
ax1.set_xscale("log")
ax1.set_xlim(3.4, 110)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("closure pass fraction", fontsize=11)
ax1.set_title("36 closure slices, $|\\sigma_{\\rm sim}/\\sigma_{\\rm data}-1|\\leq 0.10$",
              fontsize=11, loc="left")
ax1.grid(axis="y", color="0.9", lw=0.7)
ax1.set_xticks([4.18, 6.32, 10.95, 24.5])
ax1.set_xticklabels([])
ax1.minorticks_off()

# --- bottom: per-cell ratio vs pT, coloured by |eta| ---
eta_mid = {0: 0.3, 1: 0.9, 2: 1.5, 3: 2.1}
markers = {"jpsi": "o", "psi2s": "s", "ups1s": "D"}
cmap = plt.get_cmap("viridis")
all_eta = [eta_mid[r["ieta"]] for r in rows]
norm = matplotlib.colors.Normalize(vmin=0.3, vmax=2.1)

for reg, mk in markers.items():
    sel = [r for r in rows if r["region"] == reg]
    xs = [np.sqrt(r["pt"][0] * r["pt"][1]) for r in sel]
    ys = [r["ratio"] for r in sel]
    cs = [eta_mid[r["ieta"]] for r in sel]
    ax2.scatter(xs, ys, c=cs, cmap=cmap, norm=norm, marker=mk, s=46,
                edgecolor="white", linewidth=0.6, zorder=5,
                label={"jpsi": "$J/\\psi$", "psi2s": "$\\psi(2S)$", "ups1s": "$\\Upsilon(1S)$"}[reg])

ax2.axhspan(0.9, 1.1, color="0.92", zorder=0)
ax2.axhline(1.0, color="0.45", ls="--", lw=1.0)
ax2.axvspan(40, 110, color="0.94", zorder=0)
ax2.axvline(40, color="0.45", ls="--", lw=1.0)
ax2.text(46, 0.42, "no width anchor", fontsize=9, color="0.35", va="center")
ax2.set_xscale("log")
ax2.set_xlim(3.4, 110)
ax2.set_ylim(0.18, 1.52)
ax2.set_xlabel("muon $p_T$ [GeV]", fontsize=11)
ax2.set_ylabel("$\\sigma_{\\rm sim}/\\sigma_{\\rm data}$", fontsize=11)
ax2.set_title("per-cell ratio: the pattern is in $|\\eta|$, not $p_T$", fontsize=11, loc="left")
ax2.grid(color="0.93", lw=0.6)
ax2.set_xticks([4.18, 6.32, 10.95, 24.5])
ax2.set_xticklabels(["4.2", "6.3", "11.0", "24.5"])
ax2.minorticks_off()

# legends
handles, labels_ = ax2.get_legend_handles_labels()
leg1 = ax2.legend(handles, labels_, loc="upper right", frameon=True, fontsize=9, title="region")
ax2.add_artist(leg1)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax2, fraction=0.035, pad=0.01)
cbar.set_label("mean $|\\eta|$ of cell", fontsize=9)
cbar.ax.tick_params(labelsize=8)

fig.text(0.01, 0.005,
         "Closure is a self-consistency test, not an efficiency measurement. No slice exists above 40 GeV; the shaded region is extrapolation.",
         fontsize=8, color="0.35")

fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
print("wrote", OUT)
print("pass counts by pT:")
for key in sorted(bins):
    rs = bins[key]
    print(key, sum(r['pass'] for r in rs), '/', len(rs), [round(r['ratio'],3) for r in rs])
print("total", sum(r['pass'] for r in rows), '/', len(rows))