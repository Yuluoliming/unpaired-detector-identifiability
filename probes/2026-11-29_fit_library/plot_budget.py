"""Error budget candidates for the twelve parameters on J/psi: floor, background method, weight bound."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = json.load(open(os.path.join(HERE, "ksyst_table.json"), encoding="utf-8"))["J"]
W = json.load(open(os.path.join(HERE, "ksyst_weight_J.json"), encoding="utf-8"))
NAMES = ["a/g0","kappa/g0","c/g0","s/g0","d/g0","eps/g0","a/g1","kappa/g1","c/g1","s/g1","d/g1","eps/g1"]

ENT = TAB["entries_sigma0"]
def row(name):
    return np.array([float(v) for v in ENT[name]])

floor = row("floor")
bgm = np.abs(row("bg_method"))
wgt = np.abs(np.array(W["rows"]["weight_flat"]["entry_stat"], float))
V5 = json.load(open(os.path.join(HERE, "ksyst_v5_J.json"), encoding="utf-8"))
v5 = np.abs(np.array(V5["rows"]["weight_v5"]["entry_stat"], float))
tot = np.array(TAB["syst_over_stat"], float)

fig, ax = plt.subplots(figsize=(13.2, 5.4))
x = np.arange(12); w = 0.27
ax.bar(x - w, floor, w, label="window mean floor", color="#4C78A8")
ax.bar(x, bgm, w, label="background method (8 % of B)", color="#F58518")
ax.bar(x + w, wgt, w, label="model weight, old -> flat (bound)", color="#54A24B", alpha=0.45)
ax.bar(x + 2 * w, v5, w, label="model weight, old -> fifth version (measured)", color="#54A24B")
ax.plot(x, tot, "o", ms=5, color="#333333", label="sum in quadrature")
ax.axhline(1.0, color="#999999", ls="--", lw=0.9, label="one statistical error")
ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=20)
ax.set_ylabel("shift in units of the statistical error")
ax.set_title("J/psi: which candidate source could decide each parameter")
ax.legend(fontsize=9, ncol=2)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
out = os.path.join(HERE, "..", "..", "figures", "2026-11-29_fit_library", "systematic_budget.png")
out = os.path.abspath(out)
fig.savefig(out, dpi=160)
print("wrote", out)
for i, n in enumerate(NAMES):
    print("%-10s floor %5.2f  bg %5.2f  weight_bound %5.2f  weight_v5 %5.2f  total %5.2f" % (n, abs(floor[i]), bgm[i], wgt[i], v5[i], tot[i]))