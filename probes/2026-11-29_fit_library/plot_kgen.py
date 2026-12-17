# -*- coding: utf-8 -*-
"""Figure and the per-parameter criterion-1 numbers for kgen.py / kgen2.py.

The stored injection groups (kinject.json) are re-read with the frozen pull: for an injection of delta in parameter
k the expected centre is kgen2's m plus the change of the theta-prior piece, -V[:, k] 2 delta / P_k^2 (the tail and
yield rows do not depend on the twelve).  Writes kgen_groups.json and figures/.../injection_frozen_pull.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")
P = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
G = json.load(open(os.path.join(HERE, "kgen.json"), encoding="utf-8"))
G2 = json.load(open(os.path.join(HERE, "kgen2.json"), encoding="utf-8"))
KIN = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
V = np.array(json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))["cov"], float)
names = G["names"]
sig = np.array(G["sigma"])
m0 = np.array(G2["m_minus_truth"])
sd = np.array(G2["sd_stat"])

rows, pts = [], []
for k, nm in enumerate(names):
    gs = [g for g in KIN["groups"] if g["index"] == k]
    if not gs:
        continue
    z = []
    for g in gs:
        m = m0[k] - V[k, k] * 2.0 * g["size"] / P[k] ** 2
        pk = np.array(g["pulls"], float)[:, k]
        z.append((pk * sig[k] - m) / sd[k])
        pts.append((pk.mean(), m / sig[k], pk.std(ddof=1) / np.sqrt(pk.size), k))
    z = np.concatenate(z)
    sgn = np.concatenate([np.full(50, np.sign(g["size"])) for g in gs])
    rows.append({"name": nm, "n": int(z.size), "mean": float(z.mean()), "signed_mean": float((sgn * z).mean()),
                 "width": float(z.std(ddof=1)), "in1": int(np.sum(np.abs(z) <= 1)), "in196": int(np.sum(np.abs(z) <= 1.96)),
                 "mean_ok": bool(abs(z.mean()) <= 0.30 and abs((sgn * z).mean()) <= 0.30),
                 "count_ok": bool(108 <= np.sum(np.abs(z) <= 1) <= 163 and np.sum(np.abs(z) <= 1.96) >= 175)})
    print("%-9s frozen pull: mean %+.3f  signed %+.3f  width %.2f  |z|<1 %d  |z|<1.96 %d   mean lines %s  count lines %s"
          % (nm, rows[-1]["mean"], rows[-1]["signed_mean"], rows[-1]["width"], rows[-1]["in1"], rows[-1]["in196"],
             rows[-1]["mean_ok"], rows[-1]["count_ok"]))
json.dump({"note": "stored kinject.json groups read with pull = (theta_hat - m) / sqrt(V_stat); the draw is "
                   "kfit.toy_gauss (no floor, fixed template), so the counts are not a test of the fit",
           "rows": rows}, open(os.path.join(HERE, "kgen_groups.json"), "w", encoding="utf-8"), indent=1)

x = np.arange(12)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
pr, tl = np.array(G2["pieces_over_sigma"]["prior"]), np.array(G2["pieces_over_sigma"]["tail"])
ax[0].bar(x, pr, 0.6, color="tab:blue", alpha=0.6, label="expected centre: twelve prior rows (carried twice)")
ax[0].bar(x, tl, 0.6, bottom=np.where(np.sign(tl) == np.sign(pr), pr, 0.0), color="tab:orange", alpha=0.6,
          label=r"expected centre: tail rows $(N_c-N_m)/\sigma$")
ax[0].plot(x, G2["m_minus_truth_over_sigma"], "k_", ms=14, mew=2, label="expected centre, noiseless fit")
A = G["stored_zero"]
ax[0].errorbar(x - 0.12, A["raw_mean"], yerr=np.array(A["raw_width"]) / np.sqrt(A["n"]), fmt="o", color="tab:red",
               ms=4, capsize=2, label="stored run, 200 zero-injection toys")
B = G["new_generator"]
ax[0].errorbar(x + 0.12, B["raw_mean"], yerr=np.array(B["raw_width"]) / np.sqrt(B["n"]), fmt="s", color="tab:green",
               ms=4, capsize=2, label="floor and redrawn template, 200 toys")
ax[0].axhline(0, color="0.5", lw=0.8)
ax[0].set_ylabel(r"mean of $(\hat\theta-\theta^*)/\sigma_{\rm posterior}$")
ax[0].set_title("zero injection: the means are the expected centre")
ax[0].set_ylim(-1.25, 0.6)
ax[0].legend(fontsize=6.5, loc="lower left")
ax[1].plot(x, G2["sd_stat_over_sigma"], "k_", ms=14, mew=2, label=r"algebra: $\sqrt{V_{\rm stat}/V_{\rm posterior}}$")
ax[1].plot(x - 0.12, A["raw_width"], "o", color="tab:red", ms=5, label="stored run (no floor, fixed template)")
ax[1].plot(x + 0.12, B["raw_width"], "s", color="tab:green", ms=5, label="floor and redrawn template")
ax[1].plot(x + 0.12, G2["new_generator"]["z_width"], "D", mfc="none", color="tab:green", ms=6,
           label=r"same toys, frozen pull $(\hat\theta-m)/\sqrt{V_{\rm stat}}$")
ax[1].axhline(1, color="0.5", lw=0.8)
ax[1].set_ylim(0, 1.25)
ax[1].set_ylabel("pull width")
ax[1].set_title("zero injection: widths")
ax[1].legend(fontsize=6.5, loc="lower left")
for a in ax[:2]:
    a.set_xticks(x)
    a.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
pts = np.array(pts)
sc = ax[2].scatter(pts[:, 1], pts[:, 0], c=pts[:, 3], cmap="tab20", s=22, zorder=3)
ax[2].errorbar(pts[:, 1], pts[:, 0], yerr=pts[:, 2], fmt="none", ecolor="0.5", lw=0.8, zorder=2)
lim = [float(pts[:, :2].min()) - 0.1, float(pts[:, :2].max()) + 0.1]
ax[2].plot(lim, lim, color="0.5", lw=0.8)
ax[2].set_xlabel(r"expected centre for that injection, $(m-\theta^*)/\sigma_{\rm posterior}$")
ax[2].set_ylabel("stored run: mean pull of the injected parameter (50 toys)")
ax[2].set_title("forty injection groups")
cb = fig.colorbar(sc, ax=ax[2], ticks=range(12))
cb.ax.set_yticklabels(names, fontsize=6.5)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "injection_frozen_pull.png")
fig.savefig(out, dpi=180)
print("wrote", out)
