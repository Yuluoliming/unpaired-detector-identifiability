# -*- coding: utf-8 -*-
"""Figure of the injection test on fit version 4 (adapted from plot_kinject4.py; English labels)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "kinject6a.json"), encoding="utf-8"))
names, z = d["names"], d["zero"]
crit = d["criterion1"]
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
x = np.arange(12)
a = ax[0, 0]
a.bar(x, z["pull_mean"], color="#4477aa"); a.axhline(0.3, ls="--", c="k"); a.axhline(-0.3, ls="--", c="k")
a.set_xticks(x); a.set_xticklabels(names, rotation=60, fontsize=8); a.set_title("Zero injection: pull mean (line +-0.30)")
a = ax[0, 1]
a.bar(x, z["pull_width"], color="#cc6677"); a.axhline(1, c="k", lw=0.8)
a.axhspan(0.85, 1.15, color="grey", alpha=0.2); a.set_ylim(0, 1.4)
a.set_xticks(x); a.set_xticklabels(names, rotation=60, fontsize=8); a.set_title("Zero injection: pull width (band 0.85-1.15, reference)")
r = [c["name"] for c in crit]; xr = np.arange(len(r))
a = ax[1, 0]
a.bar(xr - 0.2, [c["mean"] for c in crit], 0.4, label="mean", color="#4477aa")
a.bar(xr + 0.2, [c["signed_mean"] for c in crit], 0.4, label="signed mean", color="#ddaa33")
a.axhline(0.3, ls="--", c="k"); a.axhline(-0.3, ls="--", c="k"); a.legend(fontsize=8)
a.set_xticks(xr); a.set_xticklabels(r); a.set_title("Injected (200 pulls each): means (line +-0.30)")
a = ax[1, 1]
a.bar(xr - 0.2, [c["in1"] for c in crit], 0.4, label="inside +-1 (108..163)", color="#4477aa")
a.bar(xr + 0.2, [c["in196"] for c in crit], 0.4, label="inside +-1.96 (>=175)", color="#228833")
for v in (108, 163, 175):
    a.axhline(v, ls="--", c="k", lw=0.8)
a.set_ylim(80, 205); a.legend(fontsize=8, loc="lower right")
a.set_xticks(xr); a.set_xticklabels(r); a.set_title("Injected: counts out of 200")
fig.suptitle("variant A: prior rows of c, s kept as auxiliary measurements; not protocol v2\n(probe, sandbox; fit version 4, Vq); e = %.2f (line 29.8)" % z["e"])
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "figures", "2026-12-04_twelve_parameters_under_the_rule")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "injection_v2_fit_v4_q_variant_a.png"), dpi=130)
print("ok", out)
