"""Figure for the control-row diagnostic: kctrl_summary.json, kctrl.json, kctrl3.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

k = json.load(open("kctrl.json"))
s = json.load(open("kctrl_summary.json"))
C = {"J": "#1f77b4", "Z": "#d62728"}
L = {"J": r"$J/\psi$", "Z": r"$Z$"}
fig, ax = plt.subplots(1, 3, figsize=(16.6, 5.0))

# (a) dispersion vs control chi2 per row
for res in ("J", "Z"):
    ax[0].scatter(s[res]["ss_dispersion"], s[res]["ctrl_per_row"], s=46, color=C[res],
                  label="%s, r = %.2f" % (L[res], s[res]["corr"]))
    for x, y, c in zip(s[res]["ss_dispersion"], s[res]["ctrl_per_row"], s[res]["cells"]):
        ax[0].annotate(str(c), (x, y), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax[0].axhline(1.0, color="0.35", lw=1, ls="--")
ax[0].axvline(1.0, color="0.35", lw=1, ls=":")
ax[0].set_xlabel("same-sign template's local over-dispersion (1 = Poisson)")
ax[0].set_ylabel("control rows: $\\chi^2$ per row")
ax[0].legend(frameon=False, fontsize=9)
ax[0].set_title("(a) the excess follows the template's scatter", fontsize=11)

# (b) blocks
w = 0.36
for i, res in enumerate(("J", "Z")):
    b = k[res]["blocks"]
    ncell = len(k[res]["cells"])
    labs = ["control", "window", "tail"]
    vals = [b["ctrl"] / s[res]["ctrl_ndf"], b["win"] / (4 * ncell), b["tail"] / ncell]
    xs = np.arange(len(labs)) + (i - 0.5) * w
    ax[1].bar(xs, vals, w, color=C[res], label=L[res])
    for x, v in zip(xs, vals):
        ax[1].annotate("%.2f" % v, (x, v), ha="center", va="bottom", fontsize=8)
ax[1].axhline(1.0, color="0.35", lw=1, ls="--")
ax[1].set_xticks(np.arange(3)); ax[1].set_xticklabels(labs)
ax[1].set_ylabel("$\\chi^2$ / rows")
ax[1].legend(frameon=False, fontsize=9)
ax[1].set_title("(b) the excess is in the control rows only", fontsize=11)

# (c) parameter shifts
names = ["a_g0", "k_g0", "c_g0", "s_g0", "d_g0", "e_g0", "a_g1", "k_g1", "c_g1", "s_g1", "d_g1", "e_g1"]
xs = np.arange(12)
for i, res in enumerate(("J", "Z")):
    ax[2].bar(xs + (i - 0.5) * w, s[res]["shift_sigma"], w, color=C[res], label=L[res])
ax[2].axhline(0, color="0.3", lw=1)
for v in (1, -1):
    ax[2].axhline(v, color="0.6", lw=1, ls="--")
ax[2].set_xticks(xs); ax[2].set_xticklabels(names, rotation=45, ha="right")
ax[2].set_ylabel("(smoothed template - raw) / $\\sigma$")
ax[2].legend(frameon=False, fontsize=9)
ax[2].set_title("(c) smoothing moves the parameters by < 0.6 $\\sigma$", fontsize=11)
for a in ax:
    a.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("../../figures/2026-11-29_fit_library/control_rows.png", dpi=170)
print("wrote figures/2026-11-29_fit_library/control_rows.png")
