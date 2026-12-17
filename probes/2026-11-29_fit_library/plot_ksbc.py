# -*- coding: utf-8 -*-
"""The injection pulls under three protocols, and the metric e against its frozen line."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
NAMES = [r"$a_{g0}$", r"$\kappa_{g0}$", r"$c_{g0}$", r"$s_{g0}$", r"$d_{g0}$", r"$\epsilon_{g0}$",
         r"$a_{g1}$", r"$\kappa_{g1}$", r"$c_{g1}$", r"$s_{g1}$", r"$d_{g1}$", r"$\epsilon_{g1}$"]

def j(f):
    return json.load(open(os.path.join(HERE, f), encoding="utf-8"))

kj = j("kinject.json")
P0 = np.array(kj["zero"]["pulls"], float) if isinstance(kj.get("zero"), dict) and "pulls" in kj["zero"] else None
# the frozen 200-toy run stores the zero-injection pulls in zero.pulls
w_nom = P0.std(axis=0, ddof=1)
ka = j("kpois_gauss_on.json"); w_fix = np.array(ka["width"])
sa = np.array(j("ksbc_aligned200.json")["width"])
so = np.array(j("ksbc_oracle200.json")["width"])
e_vals = [(169.14, "frozen protocol\n200 toys"), (107.51, "aligned noise\nfixed truth, 40"),
          (47.59, "SBC\naligned, 200"), (63.68, "SBC\noracle, 200"), (50.02, "SBC, frozen\nwhitening, 200")]

fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.6))
x = np.arange(12); w = 0.2
ax[0].axhspan(0.9, 1.1, color="0.85", zorder=0)
ax[0].axhline(1.0, color="0.35", lw=1.0, zorder=1)
for i, (v, lab, c) in enumerate([(w_nom, "frozen protocol, 200 toys", "C0"), (w_fix, "aligned noise, fixed truth, 40", "C1"),
                                 (sa, "SBC, aligned, 200", "C2"), (so, "SBC, oracle, 200", "C3")]):
    ax[0].bar(x + (i - 1.5) * w, v, width=w, color=c, label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels(NAMES)
ax[0].set_ylabel("width of the pulls (unit = quoted error)")
ax[0].set_ylim(0, 1.75); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("(a) the quoted errors against the toys' scatter:\nfreely of the protocol, one half is the toy's noise model", fontsize=10)

xs = np.arange(len(e_vals))
ax[1].bar(xs, [v for v, _ in e_vals], color=["C0", "C1", "C2", "C3", "C4"], width=0.6)
ax[1].axhline(29.8, color="C3", ls="--", lw=1.2)
ax[1].text(len(e_vals) - 0.5, 33, "frozen line 29.8", color="C3", ha="right", fontsize=9)
ax[1].set_yscale("log"); ax[1].set_xticks(xs)
ax[1].set_xticklabels([l for _, l in e_vals], fontsize=8)
ax[1].set_ylabel(r"$e = N\,\bar p^T R^{-1}\bar p$")
ax[1].set_title("(b) the combined metric: even the SBC worlds stay above the line,\nso the line is not attainable by a correct fit", fontsize=10)
for i, (v, _) in enumerate(e_vals):
    ax[1].text(i, v * 1.12, "%.1f" % v, ha="center", fontsize=9)
ax[1].set_ylim(10, 400)

fig.suptitle("The data-stage injection test: what the toy noise model explains, and what it does not", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
os.makedirs(FIG, exist_ok=True)
out = os.path.join(FIG, "injection_calibration.png")
fig.savefig(out, dpi=170)
print(out)