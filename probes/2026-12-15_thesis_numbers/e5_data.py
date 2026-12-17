# -*- coding: utf-8 -*-
"""Section 6.5 from the charge rows on: priors, alarm, validation, data, held-out resonances, systematic table, open points."""
import glob
import json
import os

import numpy as np

from numcheck import ROOT, R, TEX, num, row

FS = "studies/FGDATA1/S2_solve.json"
sol = R(FS)
al = sol["alarm_and_charge"]
fb = sol["solves"]["fallback_mass_only_present"]
ch = sol["solves"]["main_with_charge_C"]["charge"]
post = sol["active_posterior"]
FV = "studies/FGV1/S9_verdict.json"
V = R(FV)
FN = "probes/2026-12-15_preread_numbers/v2_null_blocks.json"
NB = R(FN)
FG = "studies/FGDATA1/S9_verdict.json"
G = R(FG)
FQ = "probes/2026-12-10_charge_rows_four_classes/qf_alarm.json"
Q = R(FQ)

# ---------------------------------------------------------------- 6.5.3, charge rows and alarm
dbar, dpri = post["sd_post_33"][32], V["known_answers"]["KD_PRIOR"]["common_d_width_P0"]
s1, s2 = FS + " -> active_posterior.sd_post_33.32", FV + " -> known_answers.KD_PRIOR.common_d_width_P0"
num("error of $\\bar d$ is $[[2.805]]\\times10^{-4}$, and the prior width", dbar / 1e-4, s1)
num("that is constant over the detector is $[[2.801]]\\times10^{-4}$", dpri / 1e-4, s2)
num("therefore adds [[209]] \\emph{charge rows}", ch["charge_rows"], FS + " -> solves.main_with_charge_C.charge.charge_rows")
num("The width left for $\\bar d$ is then $[[2.03]]\\times10^{-3}$", al["prior_sd_common_d_C"] / 1e-3, FS + " -> alarm_and_charge.prior_sd_common_d_C")
num("from the charge rows is [[26]] times smaller", 1 / Q["Q1_Q2"]["Q1"]["rho"], FQ + " -> 1 / Q1_Q2.Q1.rho")
at = Q["row_for_section_9"]["per_shape_line_B"]
sq = FQ + " -> row_for_section_9.per_shape_line_B"
num("fakes a $\\bar d$ of $[[2.2]]\\times10^{-4}$ for a slope", at["endcap"] / 1e-4, sq + ".endcap")
num("$[[3.8]]\\times10^{-4}$ for a slope at all $\\eta$, and", at["slope"] / 1e-4, sq + ".slope")
steps = [at["step35"], at["step40"], at["step45"]]
num("and $[[5.5]]$ to $10.3\\times10^{-4}$ for a step", min(steps) / 1e-4, sq + ".step35")
num("and $5.5$ to $[[10.3]]\\times10^{-4}$ for a step", max(steps) / 1e-4, sq + ".step45")

# ---------------------------------------------------------------- 6.5.4, validation
assert V["V0_to_V5_pass"] is True and all(V["gates"].values())
W = {k: V[k] for k in ("V1", "V2", "V5")}
num("that combines their mean pulls and has [[208]] independent directions", 208, "frozen text 8.4: 216 readings minus 8 linear relations (scale is the phi-average of E)")
num("The 99.7\\% is shared by [[654]] tests", 3 * (216 + 2), "3 x (216 + 2)")
rms = [W[k]["pull_rms"]["all_216"] for k in W]
num("root mean square between [[1.001]] and 1.011", min(rms), FV + " -> V*.pull_rms.all_216")
num("root mean square between 1.001 and [[1.011]]", max(rms), FV + " -> V*.pull_rms.all_216")
rec = 100 * V["V5_recovery"]["common_d_ratio"]
num("an injected $\\bar d$ of $10^{-3}$ is returned at [[99.87]]\\%", rec, FV + " -> V5_recovery.common_d_ratio")
assert not any(W[k]["b_per_reading"]["out_of_band_indices"] for k in W)
num("None of the [[648]] counts for single readings", 3 * 216, "3 x 216; out_of_band_indices empty in V1, V2, V5")
num("is noticed in all [[50]] replicas, mostly", V["V4"]["v4_detect_count_q997"], FV + " -> V4.v4_detect_count_q997")
pe = V["V4"]["per_eta_dK_frac_q997"]
assert min(pe[2:6]) > max(pe[:2] + pe[6:]) and min(pe[2:6]) > 0.7
x2 = W["V2"]["charge_chi2_X"]
num("charge rows give $X=[[205.5]]\\pm19.8$. This", x2["mean"], FV + " -> V2.charge_chi2_X.mean")
num("charge rows give $X=205.5\\pm[[19.8]]$. This", x2["sd_emp"], FV + " -> V2.charge_chi2_X.sd_emp")
num("above the mean, $[[205.5]]+3\\times20.3=266.3$", x2["mean"], FV + " -> V2.charge_chi2_X.mean")
num("above the mean, $205.5+3\\times[[20.3]]=266.3$", x2["w"], FV + " -> V2.charge_chi2_X.w")
num("above the mean, $205.5+3\\times20.3=[[266.3]]$", x2["alarm_line"], FV + " -> V2.charge_chi2_X.alarm_line")
num("and $\\sqrt{2\\times[[205.5]]}$. No replica", x2["mean"], "the same")
assert x2["false_alarm_count"] == 0 and abs(x2["mean"] + 3 * x2["w"] - x2["alarm_line"]) < 1e-9
v6 = V["V6"]
num("the alarm fires in [[43]], 45 and 45 of 50 replicas", v6["slope"]["above_alarm"], FV + " -> V6.slope.above_alarm")
num("the alarm fires in 43, [[45]] and 45 of 50 replicas", v6["endcap"]["above_alarm"], FV + " -> V6.endcap.above_alarm")
num("the alarm fires in 43, 45 and [[45]] of 50 replicas", v6["step40"]["above_alarm"], FV + " -> V6.step40.above_alarm")


def count(o):
    if isinstance(o, dict):
        if "stopped_on_stop_line" in o:
            return np.array([1, int(not o["stopped_on_stop_line"])])
        return sum((count(v) for v in o.values()), np.zeros(2, int))
    if isinstance(o, list):
        return sum((count(v) for v in o), np.zeros(2, int))
    return np.zeros(2, int)


fits = np.zeros(2, int)
for f in glob.glob(str(ROOT / "studies/FGV1/parts/v*.json")):
    if "KV3" not in f and "kv3" not in f:
        fits += count(json.load(open(f, encoding="utf-8")))
num("None of the [[1,300]] fits of the task reached", fits[0], "studies/FGV1/parts/v*.json, counted; at the iteration limit: %d" % fits[1])
assert fits[1] == 0
num("The limit on $e$ is [[311.2]], the", W["V2"]["a_e"]["line"], FV + " -> V2.a_e.line")
num("range of a single count is [[105]] to 165 of 200", W["V2"]["b_per_reading"]["band"][0], FV + " -> V2.b_per_reading.band")
num("range of a single count is 105 to [[165]] of 200", W["V2"]["b_per_reading"]["band"][1], FV + " -> V2.b_per_reading.band")
for k, t in (("V2", "joint count are %s to %s (V2)"), ("V1", "(V2), %s to %s (V1)"), ("V5", "and %s to %s (V5)")):
    a, b = W[k]["c_pooled"]["band"]
    pa, pb = "%d,%03d" % divmod(a, 1000), "%d,%03d" % divmod(b, 1000)
    num(t % ("[[" + pa + "]]", pb), a, FV + " -> %s.c_pooled.band" % k)
    num(t % (pa, "[[" + pb + "]]"), b, FV + " -> %s.c_pooled.band" % k)
for k, lab in (("V2", "Nothing added (V2) & "), ("V1", "Realistic fields (V1) & "), ("V5", "Known changes and $\\bar d=10^{-3}$ (V5) & ")):
    w = W[k]
    row(lab, [w["a_e"]["value"], w["b_per_reading"]["min_count"], w["b_per_reading"]["max_count"], w["c_pooled"]["count"], w["pull_rms"]["all_216"], w["charge_chi2_X"]["mean"], w["charge_chi2_X"]["sd_emp"]], FV + " -> " + k)
num("Tail on the $\\Jpsi$ only (V4) & \\multicolumn{5}{@{}l@{}}{[[50]]; required: 45}", V["V4"]["v4_detect_count_q997"], FV + " -> V4")
num("slope at all $\\eta$ & \\multicolumn{5}{@{}l@{}}{[[43]], with a fake $\\bar d$ of $3.8\\times10^{-4}$}", v6["slope"]["above_alarm"], FV + " -> V6.slope")
num("{43, with a fake $\\bar d$ of $[[3.8]]\\times10^{-4}$}", at["slope"] / 1e-4, sq + ".slope")
num("slope in the endcap only & \\multicolumn{5}{@{}l@{}}{[[45]], with", v6["endcap"]["above_alarm"], FV + " -> V6.endcap")
num("{45, with a fake $\\bar d$ of $[[2.2]]\\times10^{-4}$}", at["endcap"] / 1e-4, sq + ".endcap")
num("step at 40\\GeV{} & \\multicolumn{5}{@{}l@{}}{[[45]], with", v6["step40"]["above_alarm"], FV + " -> V6.step40")
num("{45, with a fake $\\bar d$ of $[[9.0]]\\times10^{-4}$}", at["step40"] / 1e-4, sq + ".step40")

# ---------------------------------------------------------------- 6.5.5, the alarm on data
X = al["X_data"]
dist = (X - x2["mean"]) / x2["sd_emp"]
num("They give $X=[[397.2]]$, which is 9.7", X, FS + " -> alarm_and_charge.X_data")
num("They give $X=397.2$, which is [[9.7]] standard", dist, "(X_data - V2 mean) / V2 sd")
num("far above the line at [[266.3]]. Moving", al["alarm_line_V2"], FS + " -> alarm_and_charge.alarm_line_V2")
bc = sol["boundary_controls"]
num("$X$ is [[403.8]] with the softer-muon", bc["P25"]["X_data"], FS + " -> boundary_controls.P25")
num("and [[390.3]] and 394.9 with the pair", bc["T10"]["X_data"], FS + " -> boundary_controls.T10")
num("and 390.3 and [[394.9]] with the pair", bc["T14"]["X_data"], FS + " -> boundary_controls.T14")
FC = "probes/2026-12-15_fgdata1_rev1_reconciliation/reconciliation.json"
rec_ = R(FC)
cl = rec_["S2_solve"]["X_by_class_REV1"]
sc = FC + " -> S2_solve.X_by_class_REV1"
num("boosted pair, [[94.7]] for 51 rows", cl["soft>=30,pair>=12"]["chi2"], sc)
num("boosted pair, 94.7 for [[51]] rows", cl["soft>=30,pair>=12"]["rows"], sc)
num("above 30\\GeV{} and [[204.0]] for 64 rows", cl["soft<30,pair>=12"]["chi2"], sc)
num("above 30\\GeV{} and 204.0 for [[64]] rows", cl["soft<30,pair>=12"]["rows"], sc)
top = al["top_10_charge_rows"]
assert sum(t["class_name"] == "soft lo, pair hi" for t in top) == 8 and "Eight of the ten largest" in TEX
num("single pulls up to $[[+4.7]]$ and $-4.4$", max(t["pull"] for t in top), FS + " -> alarm_and_charge.top_10_charge_rows")
num("single pulls up to $+4.7$ and $[[-4.4]]$", min(t["pull"] for t in top), FS + " -> alarm_and_charge.top_10_charge_rows")
num("by those of CMS moved $d$ by about $[[5.5]]\\times10^{-4}$", 5.5, "probes/2026-11-28_z_angular_coefficients/NOTE.md lines 67, 75 (note only)")
num("moves the scale, $K$ and $L$ by at most [[0.46]] of their errors", sol["shift_with_charge_vs_mass_only"]["max_scale_K_L_post_err"], FS + " -> shift_with_charge_vs_mass_only.max_scale_K_L_post_err")

# Table 6.5: blocks
(zp, zm, zv), (jp, jm, jv) = fb["pass2"]["chi2"]
(nz, oz), (nj, oj) = fb["rows_z_j"]
gr = NB["rows_and_groups_of_the_data_solution"]
for lab, key, n, d in (("$Z$, $\\phi$ rows (387 offsets) & ", "Z phi rows", nz, zp), ("$Z$, group means & ", "Z group means", 330, zm), ("$Z$, group variances & ", "Z group variances", 330, zv),
                       ("$\\Jpsi$, $\\phi$ rows (62 offsets) & ", "J/psi phi rows", nj, jp), ("$\\Jpsi$, group means & ", "J/psi group means", 60, jm), ("$\\Jpsi$, group variances & ", "J/psi group variances", 60, jv)):
    b = NB["blocks"][key]
    assert abs(b["data_adopted"] - d) < 1e-9
    row(lab, [n, d, b["null_mean"], b["null_sd"], b["data_minus_mean_over_sd"]], FN + " -> blocks[%s]; rows: %s" % (key, FS))
num("$Z$, $\\phi$ rows ([[387]] offsets)", oz, FS + " -> solves.*.rows_z_j")
num("$\\Jpsi$, $\\phi$ rows ([[62]] offsets)", oj, FS + " -> solves.*.rows_z_j")
row("$Z$, charge rows ($X$) & ", [ch["charge_rows"], X, x2["mean"], x2["sd_emp"], dist], FS + " and " + FV)
for lab, k in (("softer muon $\\ge30$, pair $<12\\GeV$ & ", "soft>=30,pair<12"), ("softer muon $\\ge30$, pair $\\ge12\\GeV$ & ", "soft>=30,pair>=12"),
               ("softer muon $<30$, pair $<12\\GeV$ & ", "soft<30,pair<12"), ("softer muon $<30$, pair $\\ge12\\GeV$ & ", "soft<30,pair>=12")):
    row(lab, [cl[k]["rows"], cl[k]["chi2"]], sc)
bl = {k: b["data_minus_mean_over_sd"] for k, b in NB["blocks"].items()}
num("Five of the six blocks lie within [[2.3]] standard", max(abs(v) for k, v in bl.items() if k != "J/psi group variances"), FN + " -> blocks.*.data_minus_mean_over_sd", "max")
b = NB["blocks"]["J/psi group variances"]
num("groups do not: [[97.0]] for 60 rows", jv, FS)
num("the replicas give $[[43.1]]\\pm9.0$ and never", b["null_mean"], FN)
num("the replicas give $43.1\\pm[[9.0]]$ and never", b["null_sd"], FN)
num("and never more than [[72.3]]. So", b["null_max"], FN)
FR = "probes/2026-12-09_global_track_rule/gt_resid_read.json"
J2 = R(FR)["tables"]["J n2p0"]
num("The [[22]] groups with both muons in one bin", J2["d = 0 (same phi bin)"]["rows"], FR + " -> tables[J n2p0][d = 0].rows")
num("contribute [[24.5]] of it", J2["d = 0 (same phi bin)"]["v"]["chi2"], FR + " -> tables[J n2p0][d = 0].v.chi2")
num("The other [[72.5]] come", J2["d = 1 or 11"]["v"]["chi2"], FR + " -> tables[J n2p0][d = 1 or 11].v.chi2")
num("come from the [[38]] groups", J2["d = 1 or 11"]["rows"], FR + " -> tables[J n2p0][d = 1 or 11].rows")
assert abs(J2["all"]["v"]["chi2"] - jv) < 1e-6

# Table 6.6: the adopted fields
e, sd, rho = (np.array(post[k]) for k in ("readings_216", "sd_post_216", "rho_216"))
sp = FS + " -> active_posterior.readings_216, sd_post_216, rho_216"
labs = ["$-2.4$ to $-1.8$ & ", "$-1.8$ to $-1.2$ & ", "$-1.2$ to $-0.6$ & ", "$-0.6$ to $0$ & ", "$0$ to $0.6$ & ", "$0.6$ to $1.2$ & ", "$1.2$ to $1.8$ & ", "$1.8$ to $2.4$ & "]
for i, lab in enumerate(labs):
    row(lab, [1e3 * e[i], 1e3 * sd[i], rho[i], e[8 + i], sd[8 + i], rho[8 + i], 1e3 * e[16 + i], 1e3 * sd[16 + i], rho[16 + i]], sp)
gt = R("probes/2026-12-09_global_track_rule/gt_run.json")["runs"]
num("The scale averages to $([[0.983]]\\pm0.034)\\times10^{-3}$", 1e3 * e[:8].mean(), FS + " -> mean of the eight scales")
num("The scale averages to $(0.983\\pm[[0.034]])\\times10^{-3}$", 1e3 * gt["main_n2.0"]["sd"][40], "probes/2026-12-09_global_track_rule/gt_run.json -> runs.main_n2.0.sd.40 (same solution)")
assert abs(np.array(gt["main_n2.0"]["est"])[:8] - e[:8]).max() < 1e-9
num("$K$ is [[0.073]] on average for", e[10:14].mean(), FS + " -> mean of K in the four inner bins")
num("and [[0.118]] in the two outermost bins", (e[8] + e[15]) / 2, FS + " -> mean of K in the two outermost bins (%.4f, %.4f)" % (e[8], e[15]))
T = lambda a: int((a <= 0.1 ** 0.5).sum())
assert T(rho[:16]) == 16 and T(rho[24:120]) == 96 and T(rho[120:]) == 48 and T(rho[16:24]) == 0 and rho.max() < 0.9 ** 0.5
num("[[160]] of the 216 readings are fixed by the data", T(rho), FS + " -> rho_216 at or below 0.316")
num("all [[96]] averages of $E$, and the 48 of $O$", T(rho[24:120]), sp)
num("all 96 averages of $E$, and the [[48]] of $O$", T(rho[120:]), sp)
num("The other [[56]] are partial", 216 - T(rho), sp)

# ---------------------------------------------------------------- held-out resonances


def t(conf, label, q, pool="tests"):
    x = [a for a in G[pool] if a["configuration"].startswith(conf) and a["label"] == label and a["quantity"] == q]
    assert len(x) == 1, (conf, label, q, len(x))
    return x[0]


C = "combined, judged cells"
yd, ys, pd, ps = t("Ups", C, "delta"), t("Ups", C, "s"), t("psi2S", C, "delta"), t("psi2S", C, "s")
num("we expect $\\delta=[[+0.165]]\\times10^{-4}$, because", yd["expectation"], FG + " -> tests, Ups combined delta, expectation")
num("there are [[32]] tests with a joint limit", len(G["tests"]), FG + " -> tests, length")
num("joint limit of $|\\text{pull}|\\le[[3.91]]$", G["line"], FG + " -> line")
num("The largest pull is $[[+1.96]]$, the combined shift of the $\\Ups$. The outcome", G["summary"]["largest_pull"], FG + " -> summary.largest_pull")
num("for the same quantity, is $[[+3.34]]$", yd["pull_stat_only"], FG + " -> tests, Ups combined delta, pull_stat_only")
assert max(abs(a["pull_stat_only"]) for a in G["tests"]) == abs(yd["pull_stat_only"]) and G["g4_passed"] is True and G["summary"]["n_above_line"] == 0
FZ = "probes/2026-12-15_preread_numbers/frozen_spectra.json"
fz = R(FZ)["frozen"]
hw = lambda r, m: 100 * abs(fz[r]["half_width_model_over_data_minus_1"][m])
sz = FZ + " -> frozen.%s.half_width_model_over_data_minus_1.%s"
num("too narrow by [[7.5]]\\% for the $\\psitwo$ and 5.4\\%", hw("psi2S", "kernel_alone"), sz % ("psi2S", "kernel_alone"))
num("too narrow by 7.5\\% for the $\\psitwo$ and [[5.4]]\\%", hw("Ups", "kernel_alone"), sz % ("Ups", "kernel_alone"))
num("agree with the data to [[1.0]]\\% and 0.5\\%", hw("psi2S", "fields"), sz % ("psi2S", "fields"))
num("agree with the data to 1.0\\% and [[0.5]]\\%", hw("Ups", "fields"), sz % ("Ups", "fields"))
num("fitted to, [[0.9]]\\% for the $\\Jpsi$ and 0.3\\%", hw("Jpsi", "fields"), sz % ("Jpsi", "fields"))
num("fitted to, 0.9\\% for the $\\Jpsi$ and [[0.3]]\\%", hw("Z", "fields"), sz % ("Z", "fields"))
p17 = R("probes/2026-12-09_global_track_rule/gt_asimov_errors.json")["configurations"]["psi2S|rule, SS all"]["cells"]["17"]["expected"]
num("condition on the expected errors by [[4]]\\% for $s$", 100 * (p17["err_s"] / 0.05 - 1), "gt_asimov_errors.json -> psi2S cell 17 expected.err_s / 0.05 - 1")
num("errors by 4\\% for $s$ and [[8]]\\% for $\\delta$", 100 * (p17["err_delta1e4"] / (20 / 3) - 1), "gt_asimov_errors.json -> psi2S cell 17 expected.err_delta1e4 / 6.667 - 1")
b17, b18 = t("psi2S", "cell 17", "s", "beside"), t("psi2S", "cell 18", "s", "beside")
num("its fit gives $s=[[1.557]]\\pm0.057$, a pull", b17["value"], FG + " -> beside, psi2S cell 17 s")
num("its fit gives $s=1.557\\pm[[0.057]]$, a pull", b17["total"], FG + " -> beside, psi2S cell 17 s")
num("a pull of $[[+9.8]]$. Had it", b17["pull"], FG + " -> beside, psi2S cell 17 s")
dr = [a for a in R("probes/2026-12-15_fgdata1_rev1_reconciliation/draws.json")["readings"] if a["reading"] == "psi2S cell 17 s"][0]["FGDATA1"]
num("In [[11]] of the 20 draws of the fields", sum(v >= 1.59 for v in dr), "probes/2026-12-15_fgdata1_rev1_reconciliation/draws.json -> psi2S cell 17 s, FGDATA1 at or above 1.59")
num("In 11 of the [[20]] draws of the fields", len(dr), "the same")
y17 = t("Ups", "cell 17", "s")
num("gives an unremarkable $[[0.962]]\\pm0.078$", y17["value"], FG + " -> tests, Ups cell 17 s")
num("gives an unremarkable $0.962\\pm[[0.078]]$", y17["total"], FG + " -> tests, Ups cell 17 s")
BAR, END = "combined, four barrel cells (2, 3, 7, 8)", "combined, four cells with a muon at |eta| >= 1.2"


def line(a, exp=True):
    v = [a["value"]] + ([] if not exp else [a["expectation"]]) + [a["stat"], a["posterior"], a["total"], a["pull_stat_only"], a["pull"]]
    return v


for lab, a in (("$\\psitwo$, 6 cells, $\\delta$ & ", pd), ("$\\psitwo$, 6 cells, $s$ & ", ps), ("$\\Ups$, 8 cells, $\\delta$ & ", yd), ("$\\Ups$, 8 cells, $s$ & ", ys),
               ("$\\Ups$, 4 cells $\\abseta<1.2$, $\\delta$ & ", t("Ups", BAR, "delta", "beside")), ("$\\Ups$, 4 cells $\\abseta<1.2$, $s$ & ", t("Ups", BAR, "s", "beside")),
               ("$\\Ups$, 4 cells $\\abseta\\ge1.2$, $\\delta$ & ", t("Ups", END, "delta", "beside")), ("$\\Ups$, 4 cells $\\abseta\\ge1.2$, $s$ & ", t("Ups", END, "s", "beside")),
               ("$\\psitwo$, cell 17, $s$ & ", b17), ("$\\psitwo$, cell 18, $s$ & ", b18)):
    row(lab, line(a), FG)
ct = G["closure_of_training_resonances"]
for lab, k in (("$\\Jpsi$, 8 cells, $\\delta$; $s$ & \\multicolumn{7}{@{}l@{}}", "Jpsi|rule, SS all"), ("$Z$, 5 cells, $\\delta$; $s$ & \\multicolumn{7}{@{}l@{}}", "Z|glob, SS all")):
    row(lab, [ct[k]["delta1e4"]["mean"], ct[k]["delta1e4"]["err"], ct[k]["s"]["mean"], ct[k]["s"]["err"]], FG + " -> closure_of_training_resonances")
for n_, conf in (("6", "psi2S"), ("8", "Ups")):
    assert len([a for a in G["tests"] if a["configuration"].startswith(conf) and a["label"].startswith("cell") and a["quantity"] == "s"]) == int(n_)
sm = rec_["S9_verdict"]["summary"]
num("$X$ to $[[3]]\\times10^{-8}$, the 216 readings", rec_["S2_solve"]["X"]["main"]["difference"] / 1e-8, FC + " -> S2_solve.X.main.difference")
so = rec_["S2_solve"]["solutions"]["active (mass rows only)"]["largest_difference_of_the_216_readings_in_posterior_errors"]
num("the 216 readings to $[[3]]\\times10^{-8}$ of their errors", so / 1e-8, FC + " -> S2_solve.solutions.active")
num("The 32 pulls differ by at most [[0.06]], because", sm["largest_difference_pull"], FC + " -> S9_verdict.summary.largest_difference_pull")

# ---------------------------------------------------------------- 6.5.6, Table 6.8
KEY = {"Background shape, quadratic for linear & ": "background shape of the spectrum fit", "Smoothness length, 0.354 and 0.177 & ": "correlation length (0.354 / 0.177)",
       "$\\Jpsi$ spectrum weight, one standard deviation & ": "J/psi spectrum weight", "Pass probability, $\\Jpsi$ (three other maps) & ": "J/psi pass map (largest of three alternatives)",
       "Pass probability, held-out resonance (off) & ": "the resonance's own pass numbers off (bound)", "Pass probability, $Z$ (off) & ": "Z pass weight off (bound)",
       "Same-sign factor of the $Z$, 1.5 and 2.0 & ": "same-sign factor of the Z group rows", "Impact parameter below 0.05\\,cm & ": "|dxy| < 0.05 cm"}
for lab, k in KEY.items():
    row(lab, [a["rows"][k] for a in (pd, ps, yd, ys)], FG + " -> tests.*.rows[%s]" % k)
row("$\\pt$ weight of the $\\Upsilon$ states (off) & --- & --- & ", [a["rows"]["Upsilon pT weight off (bound)"] for a in (yd, ys)], FG + " -> rows[Upsilon pT weight off]")
zg = [np.hypot(a["rows"]["Z truth: left after the width convention (6.6 MeV)"], a["rows"]["Z truth: our generator's switches (bound 9.2 MeV)"]) for a in (pd, ps, yd, ys)]
row("Generator of the $Z$, 6.6 and 9.2\\MeV{} & ", zg, FG + " -> the two Z truth rows in quadrature")
row("Radiation by 20\\% & --- & --- & ", [yd["rows"]["total radiation changed by 20 %"]], FG + " -> rows[total radiation changed by 20 %]")
row("Pole mass of the $\\Ups$ & --- & --- & ", [yd["rows"]["error of the pole correction"]], FG + " -> rows[error of the pole correction]")
assert len(pd["rows"]) == 10 and len(yd["rows"]) == 13
wl = lambda a: max((a["beside"]["window 1.5 sigma68"], a["beside"]["window 2.5 sigma68"]), key=abs)
row("Fit window, 1.5 or 2.5 widths (larger shift) & ", [wl(a) for a in (pd, ps, yd, ys)], FG + " -> beside, window 1.5 and 2.5")
row("Fit window of the twelve-parameter fit & ", [a["beside"]["frozen window"] for a in (pd, ps, yd, ys)], FG + " -> beside, frozen window")
row("$Z$ without the global-track requirement & ", [a["beside"]["without the rule"] for a in (pd, ps, yd, ys)], FG + " -> beside, without the rule")
FE = "probes/2026-12-10_row_event_selection/ev_fit_b.json"
m = R(FE)["main_configurations"]
df = lambda r, q: m["b"][r]["combined_" + q]["mean"] - m["a"][r]["combined_" + q]["mean"]
row("Events with further muons & ", [df("psi2S", "delta1e4"), df("psi2S", "s"), df("Ups", "delta1e4"), df("Ups", "s")], FE + " -> main_configurations, b minus a")
both = [t("Ups", "combined, rule on both signs", q, "beside")["value"] - t("Ups", C, q)["value"] for q in ("delta", "s")]
row("Same-sign pairs with both global tracks & --- & --- & ", both, FG + " -> beside, rule on both signs minus the judged value")
num("shape of the background, [[0.019]], and it comes", ys["rows"]["background shape of the spectrum fit"], FG)
num("the total error of $s$ is [[0.008]]. The shift", t("Ups", BAR, "s", "beside")["total"], FG)
num("limited by the background shape ([[0.32]])", yd["rows"]["background shape of the spectrum fit"], FG)
num("the radiation in the decay ([[0.15]])", yd["rows"]["total radiation changed by 20 %"], FG)

# open points
mr = R("probes/2026-12-08_charge_asymmetry_counts/results.json")["M2_merged"]
num("the two datasets agree to [[0.3]]\\%", 100 * max(abs(v - 1) for r in ("barrel", "endcap") for v in mr[r]["dm_over_tau"]["ratio"][3:]), "probes/2026-12-08_charge_asymmetry_counts/results.json -> M2_merged.*.dm_over_tau.ratio, pT >= 20")
K = {w: np.array(gt["main_" + w]["est"])[18:22].mean() for w in ("n1.5", "n2.0", "n2.5", "frozen")}
sk = "probes/2026-12-09_global_track_rule/gt_run.json -> runs.main_%s.est, K in the four inner bins"
num("for $\\abseta<1.2$ it is [[0.068]], 0.073 and 0.077", K["n1.5"], sk % "n1.5")
num("for $\\abseta<1.2$ it is 0.068, [[0.073]] and 0.077", K["n2.0"], sk % "n2.0")
num("for $\\abseta<1.2$ it is 0.068, 0.073 and [[0.077]]", K["n2.5"], sk % "n2.5")
num("and [[0.093]] in the fixed window", K["frozen"], sk % "frozen")
FT = "probes/2026-12-04_stretch_function/sf_result.json"
sf = R(FT)["final"]
sl = dict(zip(sf["names"], sf["slope"]))
core = [v for k, v in sl.items() if k.startswith("g0") and k.endswith("z0-1")]
sho = [v for k, v in sl.items() if k.startswith("g0") and k.endswith("z1-2")]
num("gives [[1.05]] to 1.08 for the core", min(core), FT + " -> final.slope, g0, 0 to 1 widths")
num("gives 1.05 to [[1.08]] for the core", max(core), FT + " -> final.slope, g0, 0 to 1 widths")
num("and [[1.08]] to 1.22 for the shoulders", min(sho), FT + " -> final.slope, g0, 1 to 2 widths")
num("and 1.08 to [[1.22]] for the shoulders", max(sho), FT + " -> final.slope, g0, 1 to 2 widths")
FX = "probes/2026-12-10_row_event_selection/ev_rows_full.json"
er = R(FX)
zz, jj = er["Z_pairs_read_range_77_105_rule"], er["J_pairs_read_range_rule_above_steps"]
num("further muons ([[20.1]]\\% more pairs at the $Z$", 100 * zz["X"][0] / zz["M"][0], FX + " -> Z_pairs_read_range_77_105_rule, X / M")
num("and [[42.0]]\\% more at the $\\Jpsi$)", 100 * jj["X"] / jj["M"], FX + " -> J_pairs_read_range_rule_above_steps, X / M")
mk = R("probes/2026-12-10_section9_rows/rs_read.json")["row_C_event_selection"]["evg2"]["moves"][16:24]
sm_ = "probes/2026-12-10_section9_rows/rs_read.json -> row_C_event_selection.evg2.moves, K"
num("by [[1.2]] to 3.8 of its errors", min(mk), sm_)
num("by 1.2 to [[3.8]] of its errors", max(mk), sm_)
FY = "probes/2026-12-10_row_event_selection/ev_extra.json"
hz = R(FY)["c"]["Z"]["all"]
num("half-width of the $Z$ peak is [[4.79]]\\GeV{} instead", hz["X_A"]["halfwidth"], FY + " -> c.Z.all.X_A.halfwidth")
num("is 4.79\\GeV{} instead of [[2.91]]\\GeV{}", hz["M"]["halfwidth"], FY + " -> c.Z.all.M.halfwidth")
num("moves the $\\Ups$ by only $[[0.005]]\\times10^{-4}$", zg[2], FG + " -> the two Z truth rows in quadrature")
FW = "probes/2026-12-09_global_track_rule/interp/gi_z_wing_p1.json"
wg = R(FW)["rows"]
num("hold $[[1{,}254]]\\pm304$ pairs more", wg["Z|glob|N"]["sum"], FW + " -> rows[Z|glob|N]")
num("hold $1{,}254\\pm[[304]]$ pairs more", wg["Z|glob|N"]["err"], FW + " -> rows[Z|glob|N]")
num("and $[[2{,}122]]\\pm313$ before", wg["Z|all|Nnp"]["sum"], FW + " -> rows[Z|all|Nnp]")
num("and $2{,}122\\pm[[313]]$ before", wg["Z|all|Nnp"]["err"], FW + " -> rows[Z|all|Nnp]")
num("produced a sawtooth of $[[5.7]]\\times10^{-3}$ in the endcap", 5.7, "probes/2026-12-10_common_d_prior/NOTE.md, section On data (r.m.s. difference of neighbouring rows; note only)")

src = (ROOT / "studies/FGDATA1/fgdata1_solve.py").read_text(encoding="utf-8")
import re as _re
num("(the same-sign pairs times [[1.75]] for the $Z$", float(_re.search(r"^KSS_MAIN\s*=\s*([0-9.]+)", src, _re.M).group(1)), "studies/FGDATA1/fgdata1_solve.py -> KSS_MAIN")
_mv = R("probes/2026-12-10_section9_rows/rs_read.json")["row_C_event_selection"]["evg2"]["moves"]
num("and moves the scale by at most [[0.46]]. The added", max(abs(v) for v in _mv[:8]), "probes/2026-12-10_section9_rows/rs_read.json -> row_C_event_selection.evg2.moves[0:8]")
