# -*- coding: utf-8 -*-
"""Figure for the data check of the priors of the phi-average of O (dp_data.py): what each prior does to the main
configuration on data (mass rows only).  PROBE; reads stored files only.

  (a) the phi-average of O per fine eta row under the present prior, proposal B (levels and steps loosened) and
      variant C (levels only);
  (b) K per eta bin with its posterior error under the three;
  (c) the drop of the six chi2 blocks against the present prior, observed and what fitting noise alone would give;
  (d) the numbers side by side, closed world and data.

usage: python -B plot_dp_data.py   -> figures/2026-12-10_common_d_prior/prior_on_data.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-10_common_d_prior")
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
NE, NP = 48, 96
NG = NE * NP
COL = {"present": "#7f7f7f", "A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
LAB = {"present": "present prior", "A": "A: levels 2e-3 / 2e-2, steps loosened", "B": "B: levels 4e-3 / 4e-2, steps loosened",
       "C": "C: levels 4e-3 / 4e-2, steps as they are"}

d0, d1 = J("dp_data.json"), J("dp_data_BC.json")
f0, f1 = np.load(os.path.join(HERE, "dp_data_fields.npz")), np.load(os.path.join(HERE, "dp_data_fields_BC.npz"))
runs = {"present": d1["runs"]["present"], "A": d0["runs"]["A"], "B": d1["runs"]["B"], "C": d1["runs"]["C"]}
fields = {"present": f1["present"], "A": f0["A"], "B": f1["B"], "C": f1["C"]}
mov = {"A": d0["moves_against_present"]["A"], "B": d1["moves_against_present"]["B"], "C": d1["moves_against_present"]["C"]}
eta = -2.4 + 0.1 * (np.arange(NE) + 0.5)
prof = {k: v[NG:2 * NG].reshape(NE, NP).mean(axis=1) for k, v in fields.items()}

fig, ax = plt.subplots(1, 4, figsize=(21.5, 5.9), gridspec_kw={"width_ratios": [1.25, 1.0, 0.8, 1.05]})
fig.suptitle("The prior of the phi-average of the odd field O, tried on data (probe; main configuration, mass rows only: no charge row of the data is read; "
             "data readings are not results)", x=0.01, ha="left", fontsize=11.5)

a = ax[0]
for k in ("B", "C", "present"):
    a.step(eta, 1e3 * prof[k], where="mid", color=COL[k], lw=1.6 if k != "present" else 2.2, label=LAB[k], zorder=3 if k == "present" else 2)
for e in (-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8):
    a.axvline(e, color="0.85", lw=0.8, zorder=0)
a.axhline(0, color="0.6", lw=0.8, zorder=0)
a.set_xlabel("eta of the fine row (width 0.1); grey lines: the eight bins of the readings")
a.set_ylabel("phi-average of O per fine eta row  [1e-3]")
st = {k: np.diff(prof[k]) for k in prof}
endc = lambda s: np.sqrt(np.mean(np.r_[s[:12], s[35:]] ** 2))
a.set_title("(a) with the steps loosened (B) d(eta) goes rough in the endcap;\nC is the present profile moved by a constant\nr.m.s. step at |eta| >= 1.2 [1e-3]: present %.2f, B %.1f, C %.2f"
            % (1e3 * endc(st["present"]), 1e3 * endc(st["B"]), 1e3 * endc(st["C"])), loc="left", fontsize=10.5)
a.legend(frameon=False, fontsize=9, loc="lower left")

a = ax[1]
xb = np.arange(8)
for i, k in enumerate(("present", "B", "C")):
    e, s = np.array(runs[k]["est48"][16:24]), np.array(runs[k]["sd48"][16:24])
    a.errorbar(xb + 0.22 * (i - 1), e, yerr=s, fmt="o", ms=5, color=COL[k], capsize=2.5, lw=1.3, label=LAB[k].split(":")[0])
a.set_xticks(xb)
a.set_xticklabels(["%.1f" % v for v in (-2.1, -1.5, -0.9, -0.3, 0.3, 0.9, 1.5, 2.1)])
a.set_xlabel("eta bin (centre)")
a.set_ylabel("K (stretch of the resolution), posterior error")
kp, kb, kc = (np.array(runs[k]["est48"][16:24]) for k in ("present", "B", "C"))
sp_, sb_, sc_ = (np.array(runs[k]["sd48"][16:24]) for k in ("present", "B", "C"))
a.set_title("(b) K: under B the outermost bins drop by %.3f\nand %.3f and their error doubles (%.4f -> %.4f);\nunder C the largest move is %.2f errors"
            % (kp[0] - kb[0], kp[7] - kb[7], sp_[0], sb_[0], np.max(np.abs(kc - kp) / sp_)), loc="left", fontsize=10.5)
a.legend(frameon=False, fontsize=9, loc="upper center", ncol=1)

a = ax[2]
names = ["A", "B", "C"]
obs = [mov[k]["chi2_blocks_minus_present"] for k in names]
obs = [-float(np.sum(v)) for v in obs]
noi = [mov[k].get("drop_of_chi2", {}).get("noise_only", np.nan) for k in names]
xx = np.arange(3)
a.bar(xx - 0.19, obs, 0.36, color=[COL[k] for k in names], label="observed")
a.bar(xx + 0.19, [0 if np.isnan(v) else v for v in noi], 0.36, color="white", edgecolor=[COL[k] for k in names], hatch="///", lw=1.2, label="fitting noise alone (linear estimate)")
for i in range(3):
    a.text(xx[i] - 0.19, obs[i] + 0.5, "%.1f" % obs[i], ha="center", va="bottom", fontsize=9.5)
    a.text(xx[i] + 0.19, (0 if np.isnan(noi[i]) else noi[i]) + 0.5, "n/a" if np.isnan(noi[i]) else "%.1f" % noi[i], ha="center", va="bottom", fontsize=9.5)
a.set_xticks(xx)
a.set_xticklabels(names)
a.set_ylabel("drop of chi2 (six row blocks) against the present prior")
a.set_title("(c) what the looser prior buys in chi2", loc="left", fontsize=10.5)
a.legend(frameon=False, fontsize=8.5, loc="upper right")
a.set_ylim(min(0, min(obs) - 2), max(obs + [v for v in noi if not np.isnan(v)]) * 1.25 + 1)

a = ax[3]
a.axis("off")
cw = {"present": ("dp_run_x2lev.json", "present"), "A": ("dp_run.json", "proposed"), "B": ("dp_run_x2.json", "proposed"), "C": ("dp_run_x2lev.json", "proposed")}
rows = [("", "present", "A", "B", "C")]
vals = {k: (J(v[0])["worlds"], v[1]) for k, v in cw.items()}
ORD = ("present", "A", "B", "C")
g = lambda k, q_, arm, name: vals[k][0][q_][arm][name][vals[k][1]]
rows.append(("closed world, with charge rows:",) + ("",) * 4)
rows.append(("  injected common d recovered",) + tuple("%.4f" % (g(k, "Q1", "with", "common_d") / vals[k][0]["Q1"]["truth_common_d"]) for k in ORD))
rows.append(("  error of the common d [1e-4]",) + tuple("%.2f" % (1e4 * g(k, "Q1", "with", "posterior_error_common_d")) for k in ORD))
rows.append(("  error of d, outermost bin [1e-4]",) + tuple("%.2f" % (1e4 * g(k, "Q1", "with", "posterior_error_d_per_eta_bin")[0]) for k in ORD))
rows.append(("  fake d, slope 0.63 GeV [1e-4]",) + tuple("%.2f" % (1e4 * g(k, "Q3", "with", "common_d")) for k in ORD))
rows.append(("data, mass rows only:",) + ("",) * 4)
km = lambda k: "0" if k == "present" else "%.2f" % max(mov[k]["largest_by_group"][g] for g in ("scale", "K", "L"))
rows.append(("  largest move, scale K L [errors]",) + tuple(km(k) for k in ("present", "A", "B", "C")))
rows.append(("  error of K, outermost bin",) + tuple("%.4f" % runs[k]["sd48"][16] for k in ("present", "A", "B", "C")))
rows.append(("  r.m.s. step of d, |eta|>=1.2 [1e-3]",) + tuple("%.2f" % (1e3 * endc(st[k])) for k in ("present", "A", "B", "C")))
rows.append(("  common d from mass rows [1e-3]",) + tuple("%+.2f" % (1e3 * runs[k]["est48"][32]) for k in ("present", "A", "B", "C")))
rows.append(("     its posterior error [1e-3]",) + tuple("%.2f" % (1e3 * runs[k]["sd48"][32]) for k in ("present", "A", "B", "C")))
rows.append(("  full step at end point [errors]",) + tuple("%.4f" % runs[k]["pass_2"]["full_step_at_the_end_point_in_posterior_errors"] for k in ("present", "A", "B", "C")))
y = 0.97
a.text(0.0, 1.04, "(d) side by side", fontsize=10.5, transform=a.transAxes, va="bottom")
for r in rows:
    a.text(0.0, y, r[0], fontsize=9.3, transform=a.transAxes, va="top", color="0.15", fontweight="bold" if r[0].endswith(":") else "normal")
    for j, v in enumerate(r[1:]):
        a.text(0.62 + 0.125 * j, y, v, fontsize=9.3, transform=a.transAxes, va="top", ha="center",
               color=COL[("present", "A", "B", "C")[j]] if r[0] == "" else "0.15", fontweight="bold" if r[0] == "" else "normal")
    y -= 0.073
for s in ("top", "right"):
    for b in ax[:3]:
        b.spines[s].set_visible(False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
p = os.path.join(OUT, "prior_on_data.png")
fig.savefig(p, dpi=115)
print("wrote", p)
