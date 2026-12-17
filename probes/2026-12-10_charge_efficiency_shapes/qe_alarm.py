# -*- coding: utf-8 -*-
"""Three shapes of an unmodelled charge-dependent efficiency: what each fakes in d and how well the charge rows' own
chi2 sees it.  PROBE; reads stored outputs only (CPU); the detection probabilities are arithmetic, not runs.

Inputs
  slope    probes/2026-12-09_charge_rows_in_the_chain: qc_run.json (world Q3, a = 0.01), slope_0.0315, slope_0.07
  step     this folder: step_0.018, step_0.054        (efficiency of mu+ times 1 + a below 40 GeV)
  endcap   this folder: endcap_0.0315, endcap_0.07    (the slope, for mu+ with |eta| >= 1.2 only)
  null     the 15 noisy copies of the five worlds of qc_run.json, each minus its own centre (as qc_slope_alarm.py)
Arithmetic (as qc_slope_alarm.py): the chi2 of the charge rows in a noisy copy is taken as a non-central chi2 with
df = the null's mean and non-centrality = the chi2 at the noise-free centre; per shape, chi2 / a^2 and (faked d) / a
are straight lines in a through the measured amplitudes.  Alarm line: 3 widths sqrt(2 df) above the null's mean
(Ziqing 2026-12-10, item 7).  "Detection" = probability that one realisation is above the line.

Known answers (written before running)
  KM1  the slope's numbers computed here equal qc_slope_alarm.json: alarm line, and the faked common d at detection
       0.5 and 0.9, each within 1e-9 (relative).
  KM2  for each new shape the 6 noisy copies, minus (null mean + centre), have an r.m.s. within a factor 2 of the
       non-central width sqrt(2 (df + 2 nc)).
The predictions PE1 to PE6 of qe_run.py are judged here, as written there.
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
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
FIG = os.path.join(ROOT, "figures", "2026-12-10_charge_efficiency_shapes")
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))

W = load(QC, "qc_run.json")["worlds"]
null = np.array([r["chi2"][2][0] - W[k]["with"]["chi2"][2][0] for k in W for r in W[k]["with"]["replicas"]])
df = float(null.mean())
width = float(np.sqrt(2.0 * df))
line = df + 3.0 * width


def world(amp, src):
    """One measured world -> amplitude, faked common d, faked d per eta bin, chi2 at the centre, chi2 of the copies, posterior errors."""
    if "with" in src:                                       # qc_run.json's world Q3
        b = src["with"]
        return {"a": amp, "d": b["centre"][32], "d_eta": b["centre"][24:32], "chi": b["chi2"][2][0], "copies": [r["chi2"][2][0] for r in b["replicas"]],
                "sd": b["sd_post"][32], "sd_eta": b["sd_post"][24:32], "move": None, "solver": None}
    if "posterior_error" in src:                            # qc_run_slope.json
        return {"a": amp, "d": src["faked_common_d"], "d_eta": src["faked_O_per_eta_bin"], "chi": src["chi2_charge_rows_at_the_centre"],
                "copies": src["chi2_charge_rows_of_the_noisy_copies"], "sd": src["posterior_error"], "sd_eta": None,
                "move": src["largest_move_of_scale_K_L_in_posterior_errors"], "solver": None}
    return {"a": amp, "d": src["faked_common_d"], "d_eta": src["faked_d_per_eta_bin"], "chi": src["chi2_charge_rows_at_the_centre"],
            "copies": src["chi2_charge_rows_of_the_noisy_copies"], "sd": src["posterior_error_common_d"], "sd_eta": src["posterior_error_d_per_eta_bin"],
            "move": src["largest_move_of_scale_K_L_in_posterior_errors"], "solver": src["solver"]}


SHAPES = {"slope": [world(0.01, W["Q3"]), world(0.0315, load(QC, "slope_0.0315", "qc_run_slope.json")), world(0.07, load(QC, "slope_0.07", "qc_run_slope.json"))],
          "step": [world(a, load(HERE, "step_%g" % a, "qe_run.json")) for a in (0.018, 0.054)],
          "endcap": [world(a, load(HERE, "endcap_%g" % a, "qe_run.json")) for a in (0.0315, 0.07)]}
UNIT = {"slope": "slope of the efficiency ratio in 1/pT [GeV] (= 20 a)", "step": "step of the efficiency of mu+ below 40 GeV",
        "endcap": "slope in 1/pT [GeV] for mu+ in the endcap only (= 20 a)"}


def p_above(nc):
    return float(stats.chi2.sf(line, df)) if nc <= 0 else float(stats.ncx2.sf(line, df, nc))


out = {"label": "probe; stored outputs and arithmetic; nothing here is a result",
       "null": {"mean": df, "width_sqrt_2_mean": width, "sd_measured_15_copies": float(null.std(ddof=1)), "alarm_line": line}, "shapes": {}}
for name, ws in SHAPES.items():
    a = np.array([w["a"] for w in ws])
    chi = np.array([w["chi"] for w in ws])
    d = np.array([w["d"] for w in ws])
    de = np.array([w["d_eta"] for w in ws])
    big = int(np.argmax(np.abs(de[-1])))                     # the eta bin with the largest fake at the largest amplitude
    pc, pd, pe = np.polyfit(a, chi / a ** 2, 1), np.polyfit(a, d / a, 1), np.polyfit(a, de[:, big] / a, 1)
    chi_of, d_of, e_of = (lambda q, p=pc: q * q * np.polyval(p, q)), (lambda q, p=pd: q * np.polyval(p, q)), (lambda q, p=pe: q * np.polyval(p, q))
    rec = {"unit": UNIT[name], "measured": [], "eta_bin_with_the_largest_fake": big, "at_detection": {}}
    for w in ws:
        rec["measured"].append({"amplitude": w["a"], "faked_common_d": w["d"], "posterior_error_common_d": w["sd"], "faked_d_per_eta_bin": w["d_eta"],
                                "posterior_error_d_per_eta_bin": w["sd_eta"], "largest_faked_d_of_an_eta_bin": float(np.max(np.abs(w["d_eta"]))),
                                "chi2_at_the_centre": w["chi"], "chi2_of_the_copies": w["copies"],
                                "copies_in_widths_above_the_null": [float((v - df) / width) for v in w["copies"]], "copies_above_the_line": int(sum(v > line for v in w["copies"])),
                                "detection_arithmetic": p_above(w["chi"]), "chi2_over_common_d_squared": float(w["chi"] / w["d"] ** 2),
                                "chi2_over_largest_bin_d_squared": float(w["chi"] / np.max(np.abs(w["d_eta"])) ** 2),
                                "largest_move_of_scale_K_L_in_posterior_errors": w["move"], "solver": w["solver"]})
    rec["scaling"] = {"common_d_ratio_over_amplitude_ratio": float((d[-1] / d[0]) / (a[-1] / a[0])), "chi2_ratio_over_amplitude_ratio_squared": float((chi[-1] / chi[0]) / (a[-1] / a[0]) ** 2)}
    hi = 3.0 * a[-1]
    for prob in (0.5, 0.9):
        if p_above(float(chi_of(hi))) < prob:
            rec["at_detection"]["%g" % prob] = None
            continue
        q = float(optimize.brentq(lambda v: p_above(float(chi_of(v))) - prob, 1e-4 * a[0], hi))
        rec["at_detection"]["%g" % prob] = {"amplitude": q, "faked_common_d": float(d_of(q)), "largest_faked_d_of_an_eta_bin": float(e_of(q)),
                                            "chi2_at_the_centre": float(chi_of(q)), "outside_the_measured_amplitudes": bool(q > a[-1] or q < a[0])}
    out["shapes"][name] = rec

T = out["tests"] = {}
ref = load(QC, "qc_slope_alarm.json")
rel = lambda u, v: abs(u - v) / abs(v)
S = out["shapes"]["slope"]["at_detection"]
km1 = max(rel(line, ref["null"]["alarm_line_3_widths_above_the_null"]), rel(S["0.5"]["faked_common_d"], ref["at_given_probability_arithmetic"]["0.5"]["faked_common_d"]),
          rel(S["0.9"]["faked_common_d"], ref["at_given_probability_arithmetic"]["0.9"]["faked_common_d"]))
T["KM1"] = {"largest_relative_difference": km1, "pass": bool(km1 < 1e-9)}
for name in ("step", "endcap"):
    z = [(v - df - w["chi"]) / np.sqrt(2.0 * (df + 2.0 * w["chi"])) for w in SHAPES[name] for v in w["copies"]]
    rz = float(np.sqrt(np.mean(np.square(z))))
    T["KM2_" + name] = {"copies_minus_expectation_in_noncentral_widths": [float(v) for v in z], "rms": rz, "pass": bool(0.5 <= rz <= 2.0)}
st, en, slp = out["shapes"]["step"], out["shapes"]["endcap"], out["shapes"]["slope"]
d1 = abs(st["measured"][0]["faked_common_d"])
T["PE1"] = {"faked_common_d_at_0.018": st["measured"][0]["faked_common_d"], "hit": bool(2e-4 <= d1 <= 8e-4)}
sc = st["scaling"]
T["PE2"] = {"common_d_ratio_over_3": sc["common_d_ratio_over_amplitude_ratio"], "chi2_ratio_over_9": sc["chi2_ratio_over_amplitude_ratio_squared"],
            "hit": bool(abs(sc["common_d_ratio_over_amplitude_ratio"] - 1.0) < 0.10 and abs(sc["chi2_ratio_over_amplitude_ratio_squared"] - 1.0) < 0.25)}
ref_slope = slp["measured"][1]["chi2_over_common_d_squared"]
T["PE3"] = {"step_chi2_over_common_d_squared": [m["chi2_over_common_d_squared"] for m in st["measured"]], "slope_at_0.0315": ref_slope,
            "hit": bool(all(m["chi2_over_common_d_squared"] < ref_slope for m in st["measured"]))}
de = np.abs(np.array(en["measured"][1]["faked_d_per_eta_bin"]))
T["PE4"] = {"faked_d_per_eta_bin_at_0.07": en["measured"][1]["faked_d_per_eta_bin"], "hit": bool(np.all(de[[0, 1, 6, 7]] > 3e-4) and np.all(de[2:6] < 2e-4))}
T["PE5"] = {"endcap_chi2_over_largest_bin_d_squared": [m["chi2_over_largest_bin_d_squared"] for m in en["measured"]],
            "slope_chi2_over_largest_bin_d_squared": [m["chi2_over_largest_bin_d_squared"] for m in slp["measured"]],
            "hit": bool(min(m["chi2_over_largest_bin_d_squared"] for m in en["measured"]) > max(m["chi2_over_largest_bin_d_squared"] for m in slp["measured"]))}
mv = [m["largest_move_of_scale_K_L_in_posterior_errors"] for n in ("step", "endcap") for m in out["shapes"][n]["measured"]]
T["PE6"] = {"largest_move_of_scale_K_L_per_world": mv, "hit": bool(max(mv) < 0.3)}
rows = [(n, out["shapes"][n]["at_detection"]["0.9"]) for n in SHAPES]
out["row_for_the_systematic_table"] = {
    "what": "the fake at which the alarm fires in 9 of 10 realisations (arithmetic), per shape; the row takes the largest over the shapes tried",
    "faked_common_d_at_0.9": {n: (None if r is None else r["faked_common_d"]) for n, r in rows},
    "largest_faked_d_of_an_eta_bin_at_0.9": {n: (None if r is None else r["largest_faked_d_of_an_eta_bin"]) for n, r in rows},
    "largest_common_d": max(abs(r["faked_common_d"]) for n, r in rows if r is not None),
    "largest_d_of_an_eta_bin": max(abs(r["largest_faked_d_of_an_eta_bin"]) for n, r in rows if r is not None),
    "shapes_never_reaching_0.9_within_three_times_the_largest_amplitude": [n for n, r in rows if r is None]}
json.dump(out, open(os.path.join(HERE, "qe_alarm.json"), "w", encoding="utf-8"), indent=1)

print("null: mean %.1f, width %.1f, alarm line %.1f" % (df, width, line))
for name, rec in out["shapes"].items():
    for m in rec["measured"]:
        print("%-7s a = %-7g fake common d %+.3fe-4 (+- %.2fe-4), largest eta bin %.3fe-4 ; chi2 centre %6.1f ; copies %s = %s widths ; above the line %d of 3 ; detection %.3f"
              % (name, m["amplitude"], 1e4 * m["faked_common_d"], 1e4 * m["posterior_error_common_d"], 1e4 * m["largest_faked_d_of_an_eta_bin"], m["chi2_at_the_centre"],
                 " ".join("%.1f" % v for v in m["chi2_of_the_copies"]), " ".join("%+.1f" % v for v in m["copies_in_widths_above_the_null"]), m["copies_above_the_line"], m["detection_arithmetic"]))
    for k, v in rec["at_detection"].items():
        print("        detection %s: %s" % (k, "not reached" if v is None else "a = %.4g, fake common d %.2fe-4, largest eta bin %.2fe-4, chi2 at the centre %.1f%s"
                                            % (v["amplitude"], 1e4 * v["faked_common_d"], 1e4 * v["largest_faked_d_of_an_eta_bin"], v["chi2_at_the_centre"],
                                               " (outside the measured amplitudes)" if v["outside_the_measured_amplitudes"] else "")))
print("row: " + json.dumps(out["row_for_the_systematic_table"]))
print("tests: " + json.dumps(T))

# ---------------------------------------------------------------- figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"slope": "#0072B2", "step": "#D55E00", "endcap": "#009E73"}
MARK = {"slope": "o", "step": "s", "endcap": "^"}
LAB = {"slope": "slope in 1/pT, all eta (2026-12-09)", "step": "step below 40 GeV", "endcap": "slope in 1/pT, endcap only"}
INK = "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.0, 4.9))
for name, rec in out["shapes"].items():
    fd = 1e4 * np.abs(np.array([m["faked_common_d"] for m in rec["measured"]]))
    fe = 1e4 * np.array([m["largest_faked_d_of_an_eta_bin"] for m in rec["measured"]])
    ch = np.array([m["chi2_at_the_centre"] for m in rec["measured"]])
    a1.plot(fd, df + ch, MARK[name] + "-", color=COL[name], ms=7, mec="white", mew=1.1, lw=1.4, label=LAB[name])
    for m, x in zip(rec["measured"], fd):
        a1.plot([x] * len(m["chi2_of_the_copies"]), m["chi2_of_the_copies"], MARK[name], color=COL[name], ms=4, alpha=0.55, mec="none")
    a2.plot(fe, df + ch, MARK[name] + "-", color=COL[name], ms=7, mec="white", mew=1.1, lw=1.4, label=LAB[name])
    eta = -2.1 + 0.6 * np.arange(8)
    m = rec["measured"][-1]
    a3.plot(eta, 1e4 * np.array(m["faked_d_per_eta_bin"]), MARK[name] + "-", color=COL[name], ms=6, mec="white", mew=1.0, lw=1.3,
            label="%s, a = %g" % (LAB[name], m["amplitude"]))
for ax, xl in ((a1, "faked common d [1e-4]  (truth: 0)"), (a2, "largest faked d of an eta bin [1e-4]  (truth: 0)")):
    ax.axhspan(df - width, df + width, color="#DDDDDD", lw=0, label="nothing wrong: mean +- 1 width")
    ax.axhline(line, color="#555555", lw=1.1, ls="--")
    ax.axvline(10.0, color="#B2182B", lw=1.0, ls=":")
    ax.text(10.2, df - width + 2, "line for d: 1e-3", fontsize=8.5, color="#B2182B", ha="left", va="bottom")
    ax.text(0.99, line + 4, "alarm line: 3 widths above the null", fontsize=9, color=INK, ha="right", transform=ax.get_yaxis_transform())
    ax.set_xlabel(xl)
    ax.set_ylabel("chi2 of the 116 charge rows (expectation of a noisy copy)")
    ax.set_xlim(left=0.0)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper left", frameon=False, fontsize=9)
a1.plot([], [], "o", color="#888888", ms=4, alpha=0.55, mec="none", label="noisy copies (3 per world)")
a1.legend(loc="upper left", frameon=False, fontsize=9)
a1.set_title("(a) alarm against the faked common d", fontsize=10.5, loc="left")
a2.set_title("(b) the same against the largest fake in one eta bin", fontsize=10.5, loc="left")
a3.axhline(0.0, color="#555555", lw=0.8)
a3.set_xlabel("eta bin (width 0.6)")
a3.set_ylabel("faked d (phi-average of O) [1e-4]")
a3.grid(axis="y", color="#E6E6E6", lw=0.8)
a3.legend(loc="center", bbox_to_anchor=(0.5, 0.66), frameon=False, fontsize=9)
a3.set_title("(c) where the fake sits, at the largest amplitude run", fontsize=10.5, loc="left")
fig.suptitle("Closed world (probe): three shapes of an efficiency difference between the charges that the model does not have; Z charge rows in the chain",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "three_shapes.png"), dpi=130)
print("figure written")
