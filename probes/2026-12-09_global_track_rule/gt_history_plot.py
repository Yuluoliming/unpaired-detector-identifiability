# -*- coding: utf-8 -*-
"""Figure and one comparison for section 13.10: the iteration history of main_n2.0.  PROBE; stored outputs only (CPU).

Reads gt_run_history.json (the reference's two passes, every trial of the step halving) and the state file of the
second implementation FGREV1 (studies/FGREV1/d_state.npz: the objective before each of its 11 iterations from zero).

Known answer (written before running)
  KHP1  FGREV1's objective before each iteration equals the reference's pass-2 value within 1e-6 (absolute, on values
        of 5144 to 30795); expected far below, about 1e-8, because the two codes' sums agree to 5e-13 relative.
  KHP2  FGREV1's last step (in units of the prior scale) equals the reference's last step taken within 1 %.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
H = json.load(open(os.path.join(HERE, "gt_run_history.json"), encoding="utf-8"))
D = np.load(os.path.join(ROOT, "studies", "FGREV1", "d_state.npz"), allow_pickle=True)

P2 = H["passes"][1]["iterations"]
ref_before = np.array([it["F_before"] for it in P2])
ds_before = np.asarray(D["Fhist"], float)
out = {"label": "probe; stored outputs only; nothing here is a result",
       "iterations_reference_pass2": len(P2), "iterations_FGREV1": int(D["it"]),
       "largest_abs_difference_of_the_objective_before_each_iteration": float(np.abs(ref_before - ds_before).max()) if len(ref_before) == len(ds_before) else None,
       "objective_at_the_end": {"reference": P2[-1]["F_carried"], "FGREV1": float(D["last_F"])},
       "last_step_of_scale": {"reference": P2[-1]["largest_move_of_scale"], "FGREV1": float(D["last_step"])}}
T = out["tests"] = {}
d = out["largest_abs_difference_of_the_objective_before_each_iteration"]
T["KHP1"] = {"largest_abs_difference": d, "pass": bool(d is not None and d < 1e-6)}
r = out["last_step_of_scale"]
T["KHP2"] = {"relative_difference": abs(r["FGREV1"] / r["reference"] - 1.0), "pass": bool(abs(r["FGREV1"] / r["reference"] - 1.0) < 0.01)}
json.dump(out, open(os.path.join(HERE, "gt_history_against_fgrev1.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY, INK = "#0072B2", "#D55E00", "#8C8C8C", "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
names = ("pass 1 (rows from the kernel alone)", "pass 2 (rows at the solution of pass 1)")
for P, col, name in zip(H["passes"], (BLUE, RED), names):
    its = P["iterations"]
    n = np.arange(1, len(its) + 1)
    fend = its[-1]["F_carried"]
    fall = np.array([it["F_before"] - fend for it in its])
    a1.plot(n, fall, "-", color=col, lw=1.6, label=name)
    cut = np.array([it["lam"] < 1 for it in its])
    a1.plot(n[~cut], fall[~cut], "o", ms=6, color=col, mec="white", mew=1.0)
    a1.plot(n[cut], fall[cut], "o", ms=7, mfc="white", mec=col, mew=1.6)
    taken = np.array([it["largest_move_of_scale"] for it in its])
    full = np.array([it["largest_move_of_scale"] / it["lam"] for it in its])
    a2.plot(n, full, "--", color=col, lw=1.2)
    a2.plot(n, taken, "-", color=col, lw=1.6, label=name)
    a2.plot(n[~cut], taken[~cut], "o", ms=6, color=col, mec="white", mew=1.0)
    a2.plot(n[cut], taken[cut], "o", ms=7, mfc="white", mec=col, mew=1.6)
    for k in np.flatnonzero(cut):
        lam = its[k]["lam"]
        a2.annotate("1/%d" % round(1.0 / lam), (n[k], taken[k]), textcoords="offset points", xytext=(7, -4), fontsize=9, color=INK)
nd = np.arange(1, len(ds_before) + 1)
a1.plot(nd, ds_before - P2[-1]["F_carried"], "x", ms=8, color=INK, mew=1.3, label="second implementation (DeepSeek, own code, CPU), pass 2")
a1.set_yscale("log")
a1.set_xlabel("iteration")
a1.set_ylabel("objective before the iteration minus its final value")
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper right", frameon=False, fontsize=9)
a1.set_title("(a) the fall of the exact objective (open marker: the step was cut)", fontsize=10.5, loc="left")

a2.axhline(1e-3, color=GREY, lw=1.2)
a2.text(1.0, 1.12e-3, "stop line: step taken below 1e-3 of the prior scale", fontsize=9, color=INK)
a2.plot([], [], "--", color=GREY, lw=1.2, label="the full Gauss-Newton step before any cut")
a2.set_yscale("log")
a2.set_xlabel("iteration")
a2.set_ylabel("largest step over the unknowns [prior scale]")
a2.grid(axis="y", color="#E6E6E6", lw=0.8)
a2.legend(loc="upper right", frameon=False, fontsize=9)
a2.set_title("(b) the loop stops on a cut step; the full step stays above the line", fontsize=10.5, loc="left")
fig.suptitle("Probe: iteration history of the solve of the main configuration (full pools; the exact objective has jumps of about 3e-3)",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
figdir = os.path.join(ROOT, "figures", "2026-12-09_global_track_rule")
fig.savefig(os.path.join(figdir, "iteration_history.png"), dpi=130)
print("figure written")
