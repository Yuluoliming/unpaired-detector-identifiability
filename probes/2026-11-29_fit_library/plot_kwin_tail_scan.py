# -*- coding: utf-8 -*-
"""Figure for kwin_tail_scan.py: chi2 and the four moving parameters against the signed tail amplitude."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = json.load(open(os.path.join(HERE, "kwin_tail_scan.json"), encoding="utf-8"))
ts = sorted(float(k) for k in D["scan"])
t = np.array([0.0] + ts)
o = np.argsort(t)
dchi = np.array([0.0] + [D["scan"]["%g" % x]["dchi2"] for x in ts])
mv = np.array([[0.0] * 12] + [D["scan"]["%g" % x]["move_over_sigma"] for x in ts])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].axhline(0.0, color="0.6", lw=0.8)
ax[0].plot(t[o], dchi[o], "o-", color="tab:blue", label=r"$t\,\Delta_c$ (measured per-cell pattern)")
ax[0].plot([1.0], [D["variants"]["flat"]["dchi2"]], "s", mfc="none", color="tab:red",
           label=r"flat: every cell shifted by mean $\Delta$ = %.2f MeV" % D["mean_delta_MeV"])
ax[0].plot([1.0, 2.0], [D["variants"]["pattern"]["dchi2"], D["variants"]["pattern_x2"]["dchi2"]], "^", mfc="none",
           color="tab:green", label=r"pattern only: $\Delta_c$ minus its mean ($\times$1, $\times$2)")
ax[0].set_xlabel(r"$t$ (model window mean lowered by $t\,\Delta_c$; $t>0$ adds a low-mass tail)")
ax[0].set_ylabel(r"$\chi^2_{\rm sol}-\chi^2_{\rm sol}(t=0)$, J/$\psi$ fit, 336 d.o.f.")
ax[0].legend(fontsize=7, loc="upper center")
for k, c in ((0, "tab:blue"), (6, "tab:orange"), (1, "tab:green"), (7, "tab:red")):
    ax[1].plot(t[o], mv[o, k], "o-", color=c, label=D["names"][k])
ax[1].axhline(0.0, color="0.6", lw=0.8)
ax[1].set_xlabel(r"$t$")
ax[1].set_ylabel("parameter move / its statistical error")
ax[1].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "low_mass_tail_scan.png")
fig.savefig(out, dpi=200)
print("wrote", out)
