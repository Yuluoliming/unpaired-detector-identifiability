
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = json.load(open(os.path.join(HERE, "kwide.json")))
NAMES = D["Z"]["adopted"]["names"]
RES_LAB = {"Z": "Z", "J": "J/psi"}
COL = {"Z": ["#93b6dc", "#4a7fb5", "#1f4e79"], "J": ["#f7c97e", "#e08b2c", "#8c4a09"]}
BAND_ORDER = ["adopted", "wide1", "wide2"]

def nctrl(res, band):
    return list(D[res][band]["cells"].values())[0]["n_ctrl"]

def row(res, band):
    return np.array(D[res][band]["shift_over_sigma"], float)

print("res band     nctrl chi2_lin      chi2_quad     med_s(k2) max|sh|  |  a_g0   k_g0   c_g0   k_g1   c_g1  | lin-v-stored")
for res in ("Z", "J"):
    for band in BAND_ORDER:
        b = D[res][band]; sh = row(res, band)
        print("%-3s %-7s %3d  %7.1f/%-4d %7.1f/%-4d  %.4f   %.3f | %+5.2f %+5.2f %+5.2f %+5.2f %+5.2f | %.3f" % (
            res, band, nctrl(res, band), b["chi2_lin"], b["ndf_lin"], b["chi2_quad"], b["ndf_quad"],
            b["sigma_k2_median"], np.abs(sh).max(), sh[0], sh[1], sh[2], sh[7], sh[8],
            np.abs(np.array(b["lin_vs_stored"], float)).max()))
print()
for res in ("Z", "J"):
    for band in BAND_ORDER:
        sh = np.abs(row(res, band)); o = np.sort(sh)[::-1]
        print("  %-2s %-7s max %.3f second %.3f n>0.5 %d  chi2/row_lin %.3f quad %.3f" % (
            res, band, o[0], o[1], int((sh > 0.5).sum()),
            D[res][band]["chi2_lin"] / D[res][band]["ndf_lin"], D[res][band]["chi2_quad"] / D[res][band]["ndf_quad"]))

fig = plt.figure(figsize=(16.2, 5.4), dpi=150)
gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.55, 1.55], wspace=0.26, left=0.05, right=0.985,
                      bottom=0.18, top=0.795)

ax = fig.add_subplot(gs[0, 0])
xpos, xtick = [], []
for i, res in enumerate(("Z", "J")):
    base = i * 4.0
    for j, band in enumerate(BAND_ORDER):
        x = base + j; v = D[res][band]["sigma_k2_median"]
        ax.bar(x, v, color=COL[res][j], width=0.85, zorder=3)
        lab = "%.3f" % v
        if j > 0:
            lab += "\n%+.0f%%" % (100.0 * (v / D[res]["adopted"]["sigma_k2_median"] - 1.0))
        ax.text(x, v, lab, ha="center", va="bottom", fontsize=7.5)
        xpos.append(x); xtick.append(band)
ax.set_xticks(xpos); ax.set_xticklabels(xtick, fontsize=8)
ax.set_ylabel("median sigma(k2) over the cells", fontsize=9)
ax.set_title("(a) the shape's own error: 12 per cent (Z), 40 per cent (J/psi)", fontsize=10)
ax.grid(axis="y", alpha=0.3, zorder=0)
top = ax.get_ylim()[1]
ax.text(1.0, top * 1.03, "Z", ha="center", va="bottom", fontsize=10.5, color=COL["Z"][2], weight="bold")
ax.text(5.0, top * 1.03, "J/psi", ha="center", va="bottom", fontsize=10.5, color=COL["J"][2], weight="bold")
ax.set_ylim(0, top * 1.25)

for k, res in enumerate(("Z", "J")):
    ax = fig.add_subplot(gs[0, k + 1])
    w = 0.27
    for j, band in enumerate(BAND_ORDER):
        sh = row(res, band)
        ax.bar(np.arange(12) + (j - 1) * w, sh, width=w, color=COL[res][j], zorder=3,
               label="%s (%d control bins)" % (band, nctrl(res, band)))
    ax.axhline(0, color="k", lw=0.6)
    for y in (-0.5, 0.5):
        ax.axhline(y, color="#b03a2e", ls=":", lw=1.0, zorder=2)
    ax.set_xticks(np.arange(12)); ax.set_xticklabels(NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("shift from the linear fit, in its own sigma", fontsize=9)
    ax.set_title("(%s) %s: the twelve shifts under three control regions" % ("bc"[k], RES_LAB[res]), fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_ylim(-1.3, 1.55)

fig.suptitle("A wider control region takes a fifth to a third off the shape row, and the row does not vanish",
             fontsize=12.5, y=0.955)
out = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "control_band.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
print("wrote", out)
