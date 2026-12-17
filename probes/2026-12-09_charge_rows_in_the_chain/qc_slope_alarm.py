# -*- coding: utf-8 -*-
"""What the two steeper-slope worlds say about the alarm of the charge rows.  PROBE; reads stored outputs only (CPU).

Inputs: qc_run.json (five worlds at the first slope, 3 noisy copies each), slope_0.07/qc_run_slope.json and
slope_0.0315/qc_run_slope.json (world Q3 at slopes 1.4 and 0.63 GeV; noise-free centre and 3 noisy copies each).

What is measured and what is arithmetic.
  measured   the faked common d and the chi2 of the 116 charge rows at three slopes (0.2, 0.63, 1.4 GeV), at the
             noise-free centre and in 3 noisy copies each; the location and width of that chi2 when nothing is wrong
             (the 15 copies of the five worlds of qc_run.json, each minus its own centre).
  arithmetic the probability that one realisation is above an alarm line placed 3 widths above the null.  Model: the
             chi2 of a noisy copy is a non-central chi2 with df = the null's mean and non-centrality = the chi2 at the
             noise-free centre.  chi2(amplitude) / amplitude^2 and d(amplitude) / amplitude are taken as straight lines
             in the amplitude through the three measured points (least squares).  None of this is a run.

Written before running (2026-12-09)
  KA1  with zero non-centrality the probability above the line is the null's own tail: between 0.001 and 0.006.
  KA2  the two straight lines reproduce the three measured centres within 2 % (chi2) and 0.5 % (d).
  KA3  the 6 noisy copies of the two new worlds, minus (null mean + centre), have an r.m.s. within a factor 2 of the
       non-central width sqrt(2 (df + 2 nc)) (the model is not contradicted by the copies).
  PA1 (0.8)  at the slope 0.63 GeV the probability is between 0.35 and 0.60.
  PA2 (0.95) at the slope 1.4 GeV it is above 0.999.
  PA3 (0.6)  the fake at which the probability reaches 0.90 is between 5.3e-4 and 6.3e-4.
"""
import json
import os
import sys

import numpy as np
from scipy import optimize, stats

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-12-09_charge_rows_in_the_chain")
NROWS = 116

W = json.load(open(os.path.join(HERE, "qc_run.json"), encoding="utf-8"))["worlds"]
null = np.array([r["chi2"][2][0] - W[k]["with"]["chi2"][2][0] for k in W for r in W[k]["with"]["replicas"]])
df = float(null.mean())
w_meas = float(null.std(ddof=1))
w_theory = float(np.sqrt(2.0 * df))
line = df + 3.0 * w_theory

amps = [0.01, 0.0315, 0.07]
cen = [float(W["Q3"]["with"]["chi2"][2][0])]
fake = [float(W["Q3"]["with"]["centre"][32])]
cop = [[float(r["chi2"][2][0]) for r in W["Q3"]["with"]["replicas"]]]
sdp = [float(W["Q3"]["with"]["sd_post"][32])]
for a in ("0.0315", "0.07"):
    S = json.load(open(os.path.join(HERE, "slope_%s" % a, "qc_run_slope.json"), encoding="utf-8"))
    cen.append(float(S["chi2_charge_rows_at_the_centre"]))
    fake.append(float(S["faked_common_d"]))
    cop.append([float(v) for v in S["chi2_charge_rows_of_the_noisy_copies"]])
    sdp.append(float(S["posterior_error"]))
amps, cen, fake = np.array(amps), np.array(cen), np.array(fake)

# chi2 / amp^2 and d / amp as straight lines in amp (least squares through the three measured points)
pc = np.polyfit(amps, cen / amps ** 2, 1)
pd = np.polyfit(amps, fake / amps, 1)


def chi_of(a):
    return a * a * np.polyval(pc, a)


def d_of(a):
    return a * np.polyval(pd, a)


def p_above(nc):
    return float(stats.chi2.sf(line, df)) if nc <= 0 else float(stats.ncx2.sf(line, df, nc))


def amp_at(prob):
    return float(optimize.brentq(lambda a: p_above(chi_of(a)) - prob, 0.011, 0.069))


out = {"label": "probe; stored outputs and arithmetic; nothing here is a result", "charge_rows": NROWS,
       "null": {"copies_minus_centre": null.tolist(), "mean": df, "sd_measured": w_meas, "sd_of_a_chi2_with_that_mean": w_theory,
                "alarm_line_3_widths_above_the_null": line},
       "measured": [], "interpolation": {"chi2_over_amp2_line": pc.tolist(), "d_over_amp_line": pd.tolist()}}
for a, c, f, k, s in zip(amps, cen, fake, cop, sdp):
    out["measured"].append({"amplitude": float(a), "slope_GeV": float(20.0 * a), "faked_common_d": float(f), "posterior_error": s,
                            "chi2_at_the_centre": float(c), "chi2_of_the_copies": k,
                            "copies_in_widths_above_the_null": [float((v - df) / w_theory) for v in k],
                            "copies_above_the_line": int(sum(v > line for v in k)),
                            "linear_extrapolation_of_d_from_the_first_slope": float(fake[0] * a / amps[0]),
                            "quadratic_extrapolation_of_chi2_from_the_first_slope": float(cen[0] * (a / amps[0]) ** 2),
                            "probability_above_the_line_arithmetic": p_above(float(c))})
out["at_given_probability_arithmetic"] = {}
for prob in (0.5, 0.9, 0.977):
    a = amp_at(prob)
    out["at_given_probability_arithmetic"]["%g" % prob] = {"amplitude": a, "slope_GeV": 20.0 * a, "faked_common_d": float(d_of(a)), "chi2_at_the_centre": float(chi_of(a))}

T = out["tests"] = {}
T["KA1"] = {"probability_at_zero": p_above(0.0), "pass": bool(0.001 <= p_above(0.0) <= 0.006)}
rc = np.abs(chi_of(amps) / cen - 1.0)
rd = np.abs(d_of(amps) / fake - 1.0)
T["KA2"] = {"largest_relative_miss_chi2": float(rc.max()), "largest_relative_miss_d": float(rd.max()), "pass": bool(rc.max() < 0.02 and rd.max() < 0.005)}
z = []
for c, k in zip(cen[1:], cop[1:]):
    z += [(v - df - c) / np.sqrt(2.0 * (df + 2.0 * c)) for v in k]
rz = float(np.sqrt(np.mean(np.square(z))))
T["KA3"] = {"copies_minus_expectation_in_noncentral_widths": [float(v) for v in z], "rms": rz, "pass": bool(0.5 <= rz <= 2.0)}
p063, p14 = out["measured"][1]["probability_above_the_line_arithmetic"], out["measured"][2]["probability_above_the_line_arithmetic"]
T["PA1"] = {"probability": p063, "hit": bool(0.35 <= p063 <= 0.60)}
T["PA2"] = {"probability": p14, "hit": bool(p14 > 0.999)}
d90 = out["at_given_probability_arithmetic"]["0.9"]["faked_common_d"]
T["PA3"] = {"fake_at_0.90": d90, "hit": bool(5.3e-4 <= d90 <= 6.3e-4)}
json.dump(out, open(os.path.join(HERE, "qc_slope_alarm.json"), "w", encoding="utf-8"), indent=1)

print("null: mean %.1f, sd measured %.1f, sd of a chi2 with that mean %.1f ; alarm line %.1f" % (df, w_meas, w_theory, line))
for m in out["measured"]:
    print("slope %.2f GeV: fake %.3fe-4 (linear %.3f) ; chi2 centre %.1f (quadratic %.1f) ; copies %s = %s widths ; above the line %d of 3 ; P(arith.) %.3f"
          % (m["slope_GeV"], 1e4 * m["faked_common_d"], 1e4 * m["linear_extrapolation_of_d_from_the_first_slope"], m["chi2_at_the_centre"],
             m["quadratic_extrapolation_of_chi2_from_the_first_slope"], " ".join("%.1f" % v for v in m["chi2_of_the_copies"]),
             " ".join("%+.1f" % v for v in m["copies_in_widths_above_the_null"]), m["copies_above_the_line"], m["probability_above_the_line_arithmetic"]))
for k, v in out["at_given_probability_arithmetic"].items():
    print("P = %s: slope %.2f GeV, fake %.2fe-4, chi2 at the centre %.1f" % (k, v["slope_GeV"], 1e4 * v["faked_common_d"], v["chi2_at_the_centre"]))
print("tests: " + json.dumps(T))

# ---------------------------------------------------------------- figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY, INK = "#0072B2", "#D55E00", "#8C8C8C", "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
sl = 20.0 * amps
xs = np.linspace(0.0, 1.5, 200)

a1.plot(xs, 1e4 * fake[0] * xs / sl[0], color=GREY, lw=1.2, ls="--", label="linear extrapolation from 0.2 GeV")
a1.errorbar(sl, 1e4 * fake, yerr=1e4 * np.array(sdp), fmt="o", ms=7, color=BLUE, mec="white", mew=1.2, lw=1.6, capsize=3,
            label="faked common d (noise-free centre; bar: posterior error)")
a1.axhline(10.0, color=RED, lw=1.2)
a1.text(0.03, 10.25, "line of d: 1e-3", color=INK, fontsize=9)
for x, y in zip(sl, 1e4 * fake):
    a1.annotate("%.2f" % y, (x, y), textcoords="offset points", xytext=(8, -12), fontsize=9, color=INK)
a1.set_xlabel("slope of the efficiency ratio of the two charges in 1/pT [GeV]")
a1.set_ylabel("common d read by the fit [1e-4]  (truth: 0)")
a1.set_xlim(0.0, 1.5)
a1.set_ylim(0.0, 11.5)
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="lower right", frameon=False, fontsize=9)
a1.set_title("(a) an efficiency difference not in the model is read as d", fontsize=10.5, loc="left")

a2.axhspan(df - w_theory, df + w_theory, color="#DDDDDD", lw=0, label="nothing wrong: mean +- 1 width (15 copies)")
a2.axhline(line, color=RED, lw=1.2)
a2.text(1.48, line + 5, "alarm line: 3 widths above the null", color=INK, fontsize=9, ha="right")
a2.plot(xs, df + chi_of(xs / 20.0), color=BLUE, lw=1.6, label="expectation of a noisy copy: null mean + chi2 at the centre")
a2.plot(xs, df + cen[0] * (xs / sl[0]) ** 2, color=GREY, lw=1.2, ls="--", label="the same, quadratic extrapolation from 0.2 GeV")
for i, (x, k) in enumerate(zip(sl, cop)):
    a2.plot([x - 0.025, x, x + 0.025], k, "o", ms=6, color=BLUE, mec="white", mew=1.0, label="noisy copies (3 per slope)" if i == 0 else None)
for m, (tx, ty, ha) in zip(out["measured"][1:], ((0.66, 86.0, "left"), (1.48, 236.0, "right"))):
    a2.text(tx, ty, "slope %.2f GeV: %d of 3 copies above the line;\nP(above the line) = %.2f (arithmetic)"
            % (m["slope_GeV"], m["copies_above_the_line"], m["probability_above_the_line_arithmetic"]), fontsize=9, color=INK, ha=ha, va="top")
a2.set_xlabel("slope of the efficiency ratio of the two charges in 1/pT [GeV]")
a2.set_ylabel("chi2 of the 116 charge rows")
a2.set_xlim(0.0, 1.5)
a2.set_ylim(40.0, 345.0)
a2.grid(axis="y", color="#E6E6E6", lw=0.8)
a2.legend(loc="upper left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, 0.93))
a2.set_title("(b) what the charge rows' own chi2 shows of it", fontsize=10.5, loc="left")

fig.suptitle("Closed world (probe): efficiency of mu+ multiplied by 1 + slope / pT, absent from the model; Z charge rows in the chain",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "alarm_at_steeper_slopes.png"), dpi=130)
print("figure written")
