# -*- coding: utf-8 -*-
"""Charge rows in four classes under prior (C): what each shape of an unmodelled efficiency difference fakes in d and
how well the alarm sees it.  PROBE; reads the stored outputs of qf_run.py (CPU); the detection probabilities are
arithmetic, not runs.  No data quantity is read here.

Arithmetic (DESIGN.md, as qe_alarm.py of 2026-12-10): the alarm X of a noisy realisation is taken as a non-central
chi2 with df = the null's mean mu0 and non-centrality = X at the noise-free centre; per shape (faked d) / a and
X / a^2 are straight lines in the amplitude a through the measured amplitudes (constants where one amplitude was run).
Alarm line mu0 + 3 w, reported for two widths:
    line A   w = sqrt(2 mu0)                                  (comparable with the numbers of the two-class rows)
    line B   w = the larger of sqrt(2 mu0) and the null's measured standard deviation   <- the reading table's line
The row of section 9 takes line B and the LARGEST faked common d at 0.9 detection over all shapes run
(Ziqing 2026-12-10: smooth slopes and steps alike; say plainly whether it is above 1e-3).

Judged here as written in DESIGN.md: KP4, PF1 to PF12.
usage: python -B qf_alarm.py -> qf_alarm.json, figures/2026-12-10_charge_rows_four_classes/four_classes.png
"""
import json
import os
import sys

import numpy as np
from scipy import optimize, stats

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
FIG = os.path.join(ROOT, "figures", "2026-12-10_charge_rows_four_classes")
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))
D_LINE = 1e-3

R = load(HERE, "qf_run_main_C_b4.json")
W = R["worlds"]
ctl = {c: load(HERE, "qf_run_%s_C_b4.json" % c)["worlds"] for c in ("tauT0.5", "tauT2", "T10", "T14") if os.path.exists(os.path.join(HERE, "qf_run_%s_C_b4.json" % c))}
nrows = int(R["rows"]["charge"])

null = np.array(W["Q0"]["with"]["X_copies"])
mu0, sd0 = float(null.mean()), float(null.std(ddof=1))
wA = float(np.sqrt(2.0 * mu0))
wB = max(wA, sd0)
LINES = {"A": mu0 + 3.0 * wA, "B": mu0 + 3.0 * wB}


def p_above(nc, line):
    return float(stats.chi2.sf(line, mu0)) if nc <= 0 else float(stats.ncx2.sf(line, mu0, nc))


SHAPES = {}
for name, w in W.items():
    if ":" not in name:
        continue
    shape, amp = name.split(":")
    b = w["with"]
    SHAPES.setdefault(shape, []).append({"a": float(amp), "d": b["centre"][32], "d_eta": b["centre"][24:32], "sd": b["sd_post"][32], "X": b["X_centre"], "copies": b["X_copies"],
                                         "move": w.get("largest_move_of_scale_K_L_against_the_solve_without_in_posterior_errors"), "solver": b["solver"]})
for v in SHAPES.values():
    v.sort(key=lambda m: m["a"])

out = {"label": "probe; stored outputs and arithmetic; closed worlds; nothing here is a result", "charge_rows": nrows, "rows_per_class": R["rows"]["charge_per_class"],
       "null": {"copies": int(null.size), "mean": mu0, "sd_measured": sd0, "sqrt_2_mean": wA, "sd_measured_over_sqrt_2_mean": sd0 / wA,
                "line_A": LINES["A"], "line_B": LINES["B"], "copies_above_line_A": int((null > LINES["A"]).sum()), "copies_above_line_B": int((null > LINES["B"]).sum())},
       "shapes": {}}
for shape, ws in SHAPES.items():
    a = np.array([m["a"] for m in ws])
    X = np.array([m["X"] for m in ws])
    d = np.array([m["d"] for m in ws])
    de = np.array([m["d_eta"] for m in ws])
    big = int(np.argmax(np.abs(de[-1])))
    deg = 1 if a.size > 1 else 0
    pc, pd, pe = np.polyfit(a, X / a ** 2, deg), np.polyfit(a, d / a, deg), np.polyfit(a, de[:, big] / a, deg)
    X_of, d_of, e_of = (lambda q, p=pc: q * q * np.polyval(p, q)), (lambda q, p=pd: q * np.polyval(p, q)), (lambda q, p=pe: q * np.polyval(p, q))
    rec = {"measured": [], "eta_bin_with_the_largest_fake": big, "amplitudes_run": int(a.size), "at_detection": {}}
    for m in ws:
        rec["measured"].append({"amplitude": m["a"], "faked_common_d": m["d"], "posterior_error_common_d": m["sd"], "faked_d_per_eta_bin": m["d_eta"],
                                "largest_faked_d_of_an_eta_bin": float(np.max(np.abs(m["d_eta"]))), "X_at_the_centre": m["X"], "X_of_the_copies": m["copies"],
                                "copies_above_line_A": int(sum(v > LINES["A"] for v in m["copies"])), "copies_above_line_B": int(sum(v > LINES["B"] for v in m["copies"])),
                                "detection_arithmetic_line_A": p_above(m["X"], LINES["A"]), "detection_arithmetic_line_B": p_above(m["X"], LINES["B"]),
                                "faked_d_per_unit_amplitude": m["d"] / m["a"], "X_per_amplitude_squared": m["X"] / m["a"] ** 2,
                                "X_over_common_d_squared": m["X"] / m["d"] ** 2, "largest_move_of_scale_K_L_in_posterior_errors": m["move"],
                                "largest_full_step_at_an_end_point": m["solver"]["largest_full_step_at_an_end_point"], "solves_above_the_valve": m["solver"]["solves_above_the_valve"]})
    if a.size > 1:
        rec["scaling"] = {"faked_d_per_amplitude_ratio": float((d[-1] / a[-1]) / (d[0] / a[0])), "X_per_amplitude_squared_ratio": float((X[-1] / a[-1] ** 2) / (X[0] / a[0] ** 2))}
    for ln, line in LINES.items():
        for prob in (0.5, 0.9):
            hi = 6.0 * a[-1]
            if p_above(float(X_of(hi)), line) < prob:
                rec["at_detection"]["%s_%g" % (ln, prob)] = None
                continue
            q = float(optimize.brentq(lambda v: p_above(float(X_of(v)), line) - prob, 1e-4 * a[0], hi))
            rec["at_detection"]["%s_%g" % (ln, prob)] = {"amplitude": q, "faked_common_d": float(d_of(q)), "largest_faked_d_of_an_eta_bin": float(e_of(q)), "X_at_the_centre": float(X_of(q)),
                                                         "outside_the_measured_amplitudes": bool(q > a[-1] or q < a[0])}
    out["shapes"][shape] = rec

S = out["shapes"]
row = {s: (None if r["at_detection"]["B_0.9"] is None else abs(r["at_detection"]["B_0.9"]["faked_common_d"])) for s, r in S.items()}
rowA = {s: (None if r["at_detection"]["A_0.9"] is None else abs(r["at_detection"]["A_0.9"]["faked_common_d"])) for s, r in S.items()}
worst = max((v, s) for s, v in row.items() if v is not None)
out["row_for_section_9"] = {"what": "faked common d at which the alarm (line B) fires in 9 of 10 realisations, arithmetic; the row is the largest over the shapes run",
                            "per_shape_line_B": row, "per_shape_line_A": rowA, "largest": worst[0], "shape_of_the_largest": worst[1], "line_for_d": D_LINE,
                            "above_the_line_for_d": bool(worst[0] > D_LINE),
                            "largest_d_of_an_eta_bin_at_0.9_line_B": {s: (None if r["at_detection"]["B_0.9"] is None else abs(r["at_detection"]["B_0.9"]["largest_faked_d_of_an_eta_bin"])) for s, r in S.items()},
                            "shapes_never_reaching_0.9": [s for s, v in row.items() if v is None]}

# ---------------------------------------------------------------- judged as written
T = out["tests"] = {}
q1 = W["Q1"]["with"]
back = q1["centre"][32] / 1e-3
if all(c in ctl for c in ("tauT0.5", "tauT2")):
    ds = {"tauT0.5": ctl["tauT0.5"]["Q1"]["with"]["centre"][32], "main": q1["centre"][32], "tauT2": ctl["tauT2"]["Q1"]["with"]["centre"][32]}
    spread = (max(ds.values()) - min(ds.values())) / q1["sd_post"][32]
    T["KP4"] = {"recovered_common_d": ds, "largest_difference_in_posterior_errors": float(spread), "pass": bool(spread < 0.3)}
T["PF1"] = {"rows": nrows, "hit": bool(190 <= nrows <= 225)}
T["PF2"] = {"recovered_fraction": back, "posterior_error": q1["sd_post"][32], "hit": bool(back >= 0.995 and 0.72e-4 <= q1["sd_post"][32] <= 0.86e-4)}
m = lambda s, a: next(x for x in S[s]["measured"] if abs(x["amplitude"] - a) < 1e-12)
for key, s, a, dr, xr in (("PF3", "slope", 0.0315, (2.6e-4, 3.2e-4), (45.0, 68.0)), ("PF4", "step40", 0.018, (4.5e-4, 5.7e-4), (26.0, 42.0)),
                          ("PF5", "endcap", 0.07, (2.3e-4, 3.1e-4), (135.0, 215.0))):
    x = m(s, a)
    T[key] = {"faked_common_d": x["faked_common_d"], "X_at_the_centre": x["X_at_the_centre"],
              "hit": bool(dr[0] <= abs(x["faked_common_d"]) <= dr[1] and xr[0] <= x["X_at_the_centre"] <= xr[1])}
sc = {s: r["scaling"] for s, r in S.items() if "scaling" in r}
T["PF6"] = {"scaling": sc, "hit": bool(all(abs(v["faked_d_per_amplitude_ratio"] - 1.0) < 0.10 and abs(v["X_per_amplitude_squared_ratio"] - 1.0) < 0.25 for v in sc.values()))}
T["PF7"] = {"null_mean": mu0, "rows": nrows, "sd_over_sqrt_2_mean": sd0 / wA, "hit": bool(nrows - 12 <= mu0 <= nrows - 3 and 0.75 <= sd0 / wA <= 1.35)}
bands = {"slope": (3.3e-4, 4.4e-4), "endcap": (1.7e-4, 2.4e-4), "step40": (7.5e-4, 10.0e-4), "step35": (4.5e-4, 6.5e-4), "step45": (8.8e-4, 12e-4)}
T["PF8"] = {"faked_common_d_at_0.9_line_B": {s: row[s] for s in bands}, "bands": bands,
            "hit": bool(all(row[s] is not None and bands[s][0] <= row[s] <= bands[s][1] for s in bands))}
T["PF9"] = {"largest": worst[0], "shape": worst[1], "hit": bool(worst[1] == "step45" and 0.9e-3 <= worst[0] <= 1.15e-3),
            "probability_given_to_below_1e-3": 0.45, "largest_is_below_1e-3": bool(worst[0] < D_LINE)}
mv = {n: w["largest_move_of_scale_K_L_against_the_solve_without_in_posterior_errors"] for n, w in W.items() if ":" in n and "without" in w}
T["PF10"] = {"largest_move_of_scale_K_L": mv, "hit": bool(all((v < 0.5 if n == "endcap:0.07" else v < 0.3) for n, v in mv.items() if n.split(":")[0] in ("slope", "step40", "step45", "step35", "endcap")))}
if "neg_step40" in S:
    a_, b_ = m("neg_step40", 0.054), m("step40", 0.054)
    T["PF11"] = {"faked_common_d": [a_["faked_common_d"], b_["faked_common_d"]], "X_at_the_centre": [a_["X_at_the_centre"], b_["X_at_the_centre"]],
                 "hit": bool(abs(a_["faked_common_d"] / (-b_["faked_common_d"]) - 1.0) < 0.05 and abs(a_["X_at_the_centre"] / b_["X_at_the_centre"] - 1.0) < 0.10)}
if all(c in ctl for c in ("T10", "T14")):
    b_ = m("step40", 0.054)
    rec = {}
    for c in ("T10", "T14"):
        q, s = ctl[c]["Q1"]["with"], ctl[c]["step40:0.054"]["with"]
        rec[c] = {"posterior_error_ratio": q["sd_post"][32] / q1["sd_post"][32], "faked_common_d_ratio": s["centre"][32] / b_["faked_common_d"], "X_ratio": s["X_centre"] / b_["X_at_the_centre"],
                  "recovered_fraction_Q1": q["centre"][32] / 1e-3}
    T["PF12"] = {"controls": rec, "hit": bool(all(abs(v["posterior_error_ratio"] - 1.0) < 0.05 and abs(v["faked_common_d_ratio"] - 1.0) < 0.10 and abs(v["X_ratio"] - 1.0) < 0.20 for v in rec.values()))}
out["solver"] = {"worlds_with_a_solve_above_the_valve": [n for n, w in W.items() if w["with"]["solver"]["solves_above_the_valve"] or (("without" in w) and w["without"]["solver"]["solves_above_the_valve"])],
                 "largest_full_step_at_an_end_point": max(w["with"]["solver"]["largest_full_step_at_an_end_point"] or 0.0 for w in W.values())}
out["Q1_Q2"] = {n: {"truth_common_d": W[n]["truth"][32], "centre_common_d": W[n]["with"]["centre"][32], "posterior_error": W[n]["with"]["sd_post"][32], "rho": W[n]["with"]["rho"][32],
                    "truth_d_per_eta_bin": W[n]["truth"][24:32], "centre_d_per_eta_bin": W[n]["with"]["centre"][24:32], "posterior_error_d_per_eta_bin": W[n]["with"]["sd_post"][24:32],
                    "without_centre_common_d": W[n]["without"]["centre"][32], "without_posterior_error": W[n]["without"]["sd_post"][32],
                    "largest_move_of_scale_K_L": W[n].get("largest_move_of_scale_K_L_against_the_solve_without_in_posterior_errors")} for n in ("Q1", "Q2") if n in W}
json.dump(out, open(os.path.join(HERE, "qf_alarm.json"), "w", encoding="utf-8"), indent=1)

print("null (%d copies): mean %.1f (rows %d), measured sd %.1f, sqrt(2 mean) %.1f ; line A %.1f, line B %.1f" % (null.size, mu0, nrows, sd0, wA, LINES["A"], LINES["B"]))
for s, rec in S.items():
    for x in rec["measured"]:
        print("%-10s a = %-7g fake common d %+.3fe-4 (+- %.2fe-4), largest eta bin %.3fe-4 ; X centre %6.1f ; copies %s ; above A/B %d/%d ; detection A %.3f B %.3f ; move %s"
              % (s, x["amplitude"], 1e4 * x["faked_common_d"], 1e4 * x["posterior_error_common_d"], 1e4 * x["largest_faked_d_of_an_eta_bin"], x["X_at_the_centre"],
                 " ".join("%.0f" % v for v in x["X_of_the_copies"]), x["copies_above_line_A"], x["copies_above_line_B"], x["detection_arithmetic_line_A"], x["detection_arithmetic_line_B"],
                 "-" if x["largest_move_of_scale_K_L_in_posterior_errors"] is None else "%.2f" % x["largest_move_of_scale_K_L_in_posterior_errors"]))
    for k in ("A_0.9", "B_0.5", "B_0.9"):
        v = rec["at_detection"][k]
        print("        %s: %s" % (k, "not reached" if v is None else "a = %.4g, fake common d %.2fe-4, largest eta bin %.2fe-4, X at the centre %.1f%s"
                                 % (v["amplitude"], 1e4 * v["faked_common_d"], 1e4 * v["largest_faked_d_of_an_eta_bin"], v["X_at_the_centre"], " (outside the measured amplitudes)" if v["outside_the_measured_amplitudes"] else "")))
print("row: " + json.dumps(out["row_for_section_9"]))
print("tests: " + json.dumps(T))
print("solver: " + json.dumps(out["solver"]))

# ---------------------------------------------------------------- figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"slope": "#0072B2", "endcap": "#009E73", "step40": "#D55E00", "step45": "#CC79A7", "step35": "#E69F00", "neg_step40": "#56B4E9"}
MARK = {"slope": "o", "endcap": "^", "step40": "s", "step45": "D", "step35": "v", "neg_step40": "P"}
LAB = {"slope": "slope in 1/pT, all eta", "endcap": "slope in 1/pT, endcap only", "step40": "step below 40 GeV", "step45": "step below 45 GeV",
       "step35": "step below 35 GeV", "neg_step40": "step below 40 GeV on the mu-"}
INK = "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.labelcolor": INK,
                     "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17.0, 5.2))
for s, rec in S.items():
    fd = 1e4 * np.abs(np.array([x["faked_common_d"] for x in rec["measured"]]))
    ch = np.array([x["X_at_the_centre"] for x in rec["measured"]])
    a1.plot(fd, mu0 + ch, MARK[s] + "-", color=COL[s], ms=7, mec="white", mew=1.1, lw=1.4, label=LAB[s])
    for x, v in zip(rec["measured"], fd):
        a1.plot([v] * len(x["X_of_the_copies"]), x["X_of_the_copies"], MARK[s], color=COL[s], ms=4, alpha=0.55, mec="none")
a1.axhspan(mu0 - wB, mu0 + wB, color="#DDDDDD", lw=0, label="nothing wrong: mean +- 1 width (24 copies)")
a1.axhline(LINES["B"], color="#555555", lw=1.1, ls="--")
a1.text(0.99, LINES["B"] + 4, "alarm line: 3 widths above the null", fontsize=9, color=INK, ha="right", transform=a1.get_yaxis_transform())
a1.axvline(1e4 * D_LINE, color="#B2182B", lw=1.0, ls=":")
a1.set_xlabel("|faked common d| [1e-4]  (truth: 0)")
a1.set_ylabel("X: chi2 of the %d charge rows (expectation of a noisy copy)" % nrows)
a1.set_xlim(left=0.0)
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper left", frameon=False, fontsize=8.5)
a1.set_title("(a) alarm against the faked common d; small markers: noisy copies", fontsize=10.5, loc="left")
names = [s for s in S if row[s] is not None]
ypos = np.arange(len(names))[::-1]
a2.barh(ypos + 0.18, [1e4 * row[s] for s in names], height=0.32, color=[COL[s] for s in names], label="four classes, line B (this run)")
a2.barh(ypos - 0.18, [1e4 * rowA[s] for s in names], height=0.32, color=[COL[s] for s in names], alpha=0.45, label="four classes, line A (width sqrt(2 mean))")
for y, s in zip(ypos, names):
    a2.text(1e4 * row[s] + 0.15, y + 0.18, "%.1f" % (1e4 * row[s]), va="center", fontsize=9, color=INK)
a2.axvline(1e4 * D_LINE, color="#B2182B", lw=1.0, ls=":")
a2.text(1e4 * D_LINE + 0.1, ypos.max() + 0.62, "line for d: 1e-3", fontsize=8.5, color="#B2182B", ha="left", va="center")
a2.set_yticks(ypos)
a2.set_yticklabels([LAB[s] for s in names])
a2.set_xlabel("faked common d at which the alarm fires in 9 of 10 realisations [1e-4] (arithmetic)")
a2.set_ylim(a2.get_ylim()[0] - 1.1, a2.get_ylim()[1])
a2.legend(loc="lower right", frameon=False, fontsize=8.5)
a2.grid(axis="x", color="#E6E6E6", lw=0.8)
a2.set_title("(b) the row of section 9: the largest over the shapes run", fontsize=10.5, loc="left")
eta = -2.1 + 0.6 * np.arange(8)
for s, rec in S.items():
    x = rec["measured"][-1]
    a3.plot(eta, 1e4 * np.array(x["faked_d_per_eta_bin"]), MARK[s] + "-", color=COL[s], ms=6, mec="white", mew=1.0, lw=1.3, label="%s, a = %g" % (LAB[s], x["amplitude"]))
a3.axhline(0.0, color="#555555", lw=0.8)
a3.set_xlabel("eta bin (width 0.6)")
a3.set_ylabel("faked d (phi-average of O) [1e-4]")
a3.grid(axis="y", color="#E6E6E6", lw=0.8)
a3.set_ylim(a3.get_ylim()[0] - 0.75 * (a3.get_ylim()[1] - a3.get_ylim()[0]), a3.get_ylim()[1])
a3.legend(loc="lower left", frameon=False, fontsize=8)
a3.set_title("(c) where the fake sits, at the largest amplitude run", fontsize=10.5, loc="left")
fig.suptitle("Closed worlds (probe): efficiency differences between the charges that the model does not have; Z charge rows in four classes "
             "(softer muon 30 GeV x pair pT 12 GeV), prior (C)", fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "four_classes.png"), dpi=130)
print("figure written")
