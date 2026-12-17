# -*- coding: utf-8 -*-
"""plot_ctrl5.py -- the control-row excess against the template's own over-dispersion.

(a) per cell, the control chi2 per row predicted from the template's over-dispersion rho
    (measured from sc_i - (sc_{i-1}+sc_{i+1})/2, no fit to the data) against the observed
    value; (b) the total excess in the control rows against the number of bins merged per
    row -- per-bin scatter keeps chi2 per row and drops the total like 1/f, a smooth
    mis-modelling keeps the total and grows chi2 per row like f.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, HERE)
import kfit as K

COL = {"J": "#2C7FB8", "Z": "#D95F02"}
LAB = {"J": r"$J/\psi$", "Z": "Z"}


def main():
    d = json.load(open(os.path.join(HERE, "kctrl5.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=150)
    ax = axes[0]
    for res in ("J", "Z"):
        e = d[res]
        xs, ys, ex, ey, cells = [], [], [], [], []
        for c in K.CELLS[res]:
            v = e["cells"][str(c)]
            xs.append(v["pred_per_row"])
            ys.append(v["obs_per_row"])
            ex.append(v["sd_pred"] / v["ndf"])
            ey.append(v["sd_obs"] / v["ndf"])
            cells.append(str(c))
        ax.errorbar(xs, ys, xerr=ex, yerr=ey, fmt="o", ms=6, lw=1.2, capsize=2,
                    color=COL[res], label="%s (corr %+.2f, total %+.1f$\\sigma$)"
                    % (LAB[res], e["tot"]["corr_pred_obs_excess"], e["tot"]["z_rho"]))
        for x, y, c in zip(xs, ys, cells):
            off = {"12": (7, -9), "13": (-14, 3), "8": (7, 2), "4": (7, -11), "14": (-16, -4),
                   "9": (7, 2)}.get(c, (7, 4) if res == "J" else (7, -10))
            ax.annotate(c, (x, y), textcoords="offset points", xytext=off, fontsize=7,
                        color=COL[res])
    lo, hi = 0.60, 2.35
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="prediction = observation")
    ax.axvline(1.0, color="0.6", ls=":", lw=1.0)
    ax.axhline(1.0, color="0.6", ls=":", lw=1.0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted control-row $\\chi^2$ per row (from the template's $\\rho$)")
    ax.set_ylabel("observed control-row $\\chi^2$ per row")
    ax.set_title("(a) the template's own scatter predicts the control rows", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    for res in ("J", "Z"):
        f = d[res]["fscale"]
        fs = np.array(f["f"], float)
        exc = np.array(f["excess_units"], float)
        sd = np.array(f["sd"], float)
        ax.errorbar(fs, exc, yerr=sd, fmt="o-", ms=6, lw=1.2, capsize=2, color=COL[res],
                    label="%s, observed" % LAB[res])
        gg = np.linspace(1.0, 4.0, 40)
        ax.plot(gg, exc[0] / gg, ":", lw=1.1, color=COL[res], alpha=0.8)
        ax.plot(gg, np.full_like(gg, exc[0]), "-.", lw=1.1, color=COL[res], alpha=0.5)
        if res == "J":
            ax.plot([], [], ":", lw=1.2, color="0.35", label="per-bin scatter, total ∝ 1/f")
            ax.plot([], [], "-.", lw=1.2, color="0.35", label="smooth shape error (flat)")
    ax.axhline(0.0, color="0.4", lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4]); ax.set_xticklabels(["1", "2", "4"]); ax.minorticks_off()
    ax.set_xlabel("control bins merged per row ($f$)")
    ax.set_ylabel("total excess in the control rows (units of $\\chi^2$)")
    ax.set_title("(b) scatter falls like $1/f$, a shape error stays flat", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper right", ncol=1)
    ax.grid(alpha=0.25)

    fig.suptitle("The J/$\\psi$ control-row excess is the same-sign template's own over-dispersion", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "control_prediction.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
