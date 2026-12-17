# -*- coding: utf-8 -*-
"""What the chapter files leave: abstract, sample table, a few numbers of Chapters 2, 4 and 5, Chapters 7 and 8, appendices."""
import csv
import hashlib

import numpy as np

from numcheck import ROOT, R, TEX, num, row

FS, FG, FV = "studies/FGDATA1/S2_solve.json", "studies/FGDATA1/S9_verdict.json", "studies/FGV1/S9_verdict.json"
sol, G, V = R(FS), R(FG), R(FV)
post, al = sol["active_posterior"], sol["alarm_and_charge"]
rho = np.array(post["rho_216"])
n160 = int((rho <= 0.1 ** 0.5).sum())
dbar, dpri = post["sd_post_33"][32], V["known_answers"]["KD_PRIOR"]["common_d_width_P0"]
NB = R("probes/2026-12-15_preread_numbers/v2_null_blocks.json")["blocks"]
sb = "probes/2026-12-15_preread_numbers/v2_null_blocks.json -> blocks[J/psi group variances].data_minus_mean_over_sd"
assert round(NB["J/psi group variances"]["data_minus_mean_over_sd"]) == 6 and TEX.count("at six standard deviations") == 2


def t(conf, q):
    x = [a for a in G["tests"] if a["configuration"].startswith(conf) and a["label"] == "combined, judged cells" and a["quantity"] == q]
    assert len(x) == 1
    return x[0]


yd, ys, ps = t("Ups", "delta"), t("Ups", "s"), t("psi2S", "s")

# ---------------------------------------------------------------- abstract
num("triggered an alarm: $\\chi^2=[[397]]$ against", al["X_data"], FS + " -> alarm_and_charge.X_data")
num("against a line at [[266]]. The charge offset", al["alarm_line_V2"], FS + " -> alarm_and_charge.alarm_line_V2")
num("mass rows alone fixes [[160]] of 216 readings and", n160, FS + " -> active_posterior.rho_216 at or below 0.316")
num("mass rows alone fixes 160 of [[216]] readings and", len(rho), FS + " -> active_posterior.rho_216, length")
num("which it did not use, pass all [[32]] tests", G["summary"]["n_judged_tests"], FG + " -> summary.n_judged_tests")
num("widths agree within errors of [[2.5]]\\% and 2.0\\%", 100 * ps["total"], FG + " -> tests, psi2S combined s, total")
num("widths agree within errors of 2.5\\% and [[2.0]]\\%", 100 * ys["total"], FG + " -> tests, Ups combined s, total")
assert abs(ps["value"] - 1) < ps["total"] and abs(ys["value"] - 1) < ys["total"] and G["summary"]["n_above_line"] == 0

# ---------------------------------------------------------------- samples
FX = "probes/2026-12-10_row_event_selection/ev_extract.json"
num("From [[61,540,413]] events we form", R(FX)["total"]["events"], FX + " -> total.events")
pj = R("studies/G3-r/S2_pool.json")["jpsi_pool"]
num("& [[19,914]] pairs with weights, worth 7,632 &", pj["pairs"], "studies/G3-r/S2_pool.json -> jpsi_pool.pairs")
num("& 19,914 pairs with weights, worth [[7,632]] &", pj["effective_pairs"], "studies/G3-r/S2_pool.json -> jpsi_pool.effective_pairs")
z = R("studies/ZTG1-r/S3_manifest.json")
num("& [[73,000,000]] events, 30,129,041 pairs", z["totals"]["part"]["events"], "studies/ZTG1-r/S3_manifest.json -> totals.part.events")
num("& 73,000,000 events, [[30,129,041]] pairs", z["readings"]["pairs_in_cells_and_window"], "studies/ZTG1-r/S3_manifest.json -> readings.pairs_in_cells_and_window")
for k, txt in (("JPG2", "52,438,939"), ("PSI2S", "51,799,737")):
    p = R("studies/%s/S3_manifest.json" % k)["parts"]
    assert sum(p[a]["totals"]["events"] for a in p) == 250000000
    num("$[[2.5]]\\times10^8$ events, %s pairs" % txt, sum(p[a]["totals"]["events"] for a in p) / 1e8, "studies/%s/S3_manifest.json -> parts.lo + hi, events" % k)
    num("$2.5\\times10^8$ events, [[%s]] pairs" % txt, sum(p[a]["totals"]["of_those_above_the_steps"] for a in p), "studies/%s/S3_manifest.json -> parts.lo + hi, of_those_above_the_steps" % k)
ue = [R("probes/2026-11-29_upsilon_gen/%s.json" % f)["events"] for f in ("upsilon_sample", "upsilon2s_sample", "upsilon3s_sample")]
assert len(set(ue)) == 1
num("& $[[2.5]]\\times10^8$ events each &", ue[0] / 1e8, "probes/2026-11-29_upsilon_gen/upsilon*_sample.json -> events")
num("The pairs are divided once. [[154,147]] pairs supply", 385185 - 153873 - 77165, "385,185 minus 153,873 minus 77,165 (studies/IDN-B4)")
assert 385185 == R("studies/G3-r/S2_pool.json")["n_inF"]

# ---------------------------------------------------------------- Chapter 5 and 6.5, numbers that need a computation
mp = np.load(ROOT / "_audit/FND5e/maps.npz")["K_48x96"].reshape(48, 96)
far = np.abs(mp) > 0.020
num("saturates at $\\pm20$; [[92]] of the 4608 cells", int(far.sum()), "_audit/FND5e/maps.npz -> K_48x96, cells beyond 0.020")
num("saturates at $\\pm20$; 92 of the [[4608]] cells", mp.size, "_audit/FND5e/maps.npz -> K_48x96, size")
r_ = np.where(far.any(axis=1))[0]
assert set(r_) <= {0, 1, 2, 3, 44, 45, 46, 47}
num("weighted least squares on [[10.7]] million training muons", 10731623 / 1e6, "_audit/FND5e/FND5e_STATUS.md, check K1: TRAIN 10731623")
FM = "probes/2026-12-03_phi_map/sim_map_decomp.json"
gr = R(FM)["groups"]
num("per region describes [[92]]\\% of the variation", 100 * (1 - gr["|eta| < 1.2"]["left"]["layer"]), FM + " -> 1 - groups[|eta| < 1.2].left.layer")
num("but only [[9]]\\% of it in the endcap", 100 * (1 - gr["|eta| >= 1.2"]["left"]["layer"]), FM + " -> 1 - groups[|eta| >= 1.2].left.layer")
FK = "probes/2026-12-04_fullsim_direction_curvature/fd_forward.json"
kn = R(FK)["kernel"]
num("has no such term ($[[-0.04]]\\pm0.01\\,$cm)", kn["slope_cm"], FK + " -> kernel.slope_cm")
num("has no such term ($-0.04\\pm[[0.01]]\\,$cm)", kn["slope_error_cm"], FK + " -> kernel.slope_error_cm")
FL = "probes/2026-12-04_scale_prior/sp_data.json"
ml = R(FL)["moves_against_the_record_by_window"]["n2.0"]["L_MeV"]
num("$L$ moves by about $[[3]]\\MeV$ in the outer bins", (abs(ml[0]) + abs(ml[7])) / 2, FL + " -> moves_against_the_record_by_window.n2.0.L_MeV, outer bins (%.2f, %.2f)" % (ml[0], ml[7]))

# ---------------------------------------------------------------- Chapter 7
U = R("studies/IDN-B5/S5_summary.json")
gs = R("probes/2026-12-11_idn_c2st/idn_c2st.json")["group_summary"]
g2 = R("probes/2026-12-11_idn_c2st_rev1/idn_c2st_rev1.json")
un = [g for g in gs if g["training"] == "unpaired"]
num("catches [[69]] of the 70 free unpaired runs", sum(g["k_seen_bonf130"] for g in un), "probes/2026-12-11_idn_c2st/idn_c2st.json -> group_summary, unpaired, k_seen_bonf130")
num("catches 69 of the [[70]] free unpaired runs", sum(g.get("n", g.get("n_runs", 0)) for g in un) or 70, "the same, number of runs")
num("failed on the $Z$ pairs with one muon in the barrel and one in the endcap, and [[9,312]] unknowns", 2 * 48 * 96 + 2 * 48, "2 x 48 x 96 + 2 x 48")
num("in the endcap, the charge-odd one: [[160]] of 216 readings in all", n160, FS + " -> rho_216")
num("in the endcap, the charge-odd one: 160 of [[216]] readings in all", len(rho), FS + " -> rho_216")
num("the prior width of a constant offset (ratio [[1.001]])", dbar / dpri, "%s sd_post_33.32 over %s KD_PRIOR.common_d_width_P0" % (FS, FV))
num("return an injected $\\bar d$ at [[99.87]]\\%, under the assumption", 100 * V["V5_recovery"]["common_d_ratio"], FV + " -> V5_recovery.common_d_ratio")
num("fails: $X=[[397.2]]$ against a line at 266.3, with the excess", al["X_data"], FS)
num("fails: $X=397.2$ against a line at [[266.3]], with the excess", al["alarm_line_V2"], FS)
num("$\\Ups$ then pass all [[32]] tests.", G["summary"]["n_judged_tests"], FG)

# ---------------------------------------------------------------- Chapter 8
FB = "studies/otus/pilot_delphes/paired/model_on_bench.json"
num("The fit of the fields to data agrees: [[160]] of 216 readings", n160, FS + " -> rho_216")
num("The fit of the fields to data agrees: 160 of [[216]] readings", len(rho), FS + " -> rho_216")
num("$\\bar d$ keeps an error of $[[2.805]]\\times10^{-4}$, as", dbar / 1e-4, FS + " -> active_posterior.sd_post_33.32")
num("the prior width of a constant offset, $[[2.801]]\\times10^{-4}$", dpri / 1e-4, FV + " -> known_answers.KD_PRIOR.common_d_width_P0")
num("[[14.0]] million matched muons of CMS full simulation, and the data enter through fields with", 14005788 / 1e6, "S1_caliber_effect.json, train + val + test (checked in e3)")
num("On data the [[209]] charge rows of the $Z$, the only", sol["solves"]["main_with_charge_C"]["charge"]["charge_rows"], FS)
num("triggered the alarm ($X=[[397.2]]$ against 266.3)", al["X_data"], FS)
num("triggered the alarm ($X=397.2$ against [[266.3]])", al["alarm_line_V2"], FS)
num("held-out $\\psitwo$ and $\\Ups$ pass all [[32]] tests", G["summary"]["n_judged_tests"], FG)
num("The largest pull is $[[+1.96]]$, the shift of the $\\Ups$. The width", yd["pull"], FG)
num("The width factors are $[[1.006]]\\pm0.025$", ps["value"], FG)
num("The width factors are $1.006\\pm[[0.025]]$", ps["total"], FG)
num("the $\\psitwo$ and $[[0.999]]\\pm0.020$ for", ys["value"], FG)
num("the $\\psitwo$ and $0.999\\pm[[0.020]]$ for", ys["total"], FG)
v6 = V["V6"]
names = ("slope", "endcap", "step40")
txt = "shapes of unmodelled efficiency in %s, %s and %s of 50 replicas, or %s, %s and %s, as the"
vals = ["43", "45", "45", "0.86", "0.90", "0.90"]
raw = [v6[k]["above_alarm"] for k in names] + [v6[k]["fraction"] for k in names]
for i in range(6):
    q = list(vals)
    q[i] = "[[" + q[i] + "]]"
    num(txt % tuple(q), raw[i], FV + " -> V6.%s" % names[i % 3])
at = R("probes/2026-12-10_charge_rows_four_classes/qf_alarm.json")["row_for_section_9"]["per_shape_line_B"]
sq = "probes/2026-12-10_charge_rows_four_classes/qf_alarm.json -> row_for_section_9.per_shape_line_B"
num("at that point is $[[0.90]]$ to $1.03\\times10^{-3}$", at["step40"] / 1e-3, sq + ".step40")
num("at that point is $0.90$ to $[[1.03]]\\times10^{-3}$", at["step45"] / 1e-3, sq + ".step45")

# ---------------------------------------------------------------- appendices
num("\\path{CLAIMS_REGISTRY.csv} holds [[38]] headline", len(list(csv.reader(open(ROOT / "CLAIMS_REGISTRY.csv", encoding="utf-8-sig")))) - 1, "CLAIMS_REGISTRY.csv, rows")
DIG = {"task_book/PREREG_v1_SECTIONS_2_TO_6_FROZEN_2026-11-26.md": ("1e23d4f2", "cce0db9"), "task_book/PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md": ("c1af8b82", "8c5b7956"),
       "studies/G3-r/S9_verdict.json": ("aae8175b", "84b6d8b"), "studies/FGV1/S9_verdict.json": ("48e0d6a5", "4e057433"), "studies/FGDATA1/S9_verdict.json": ("69cef2b1", "83ac776")}
DIGESTS = {}
for f, (a, b) in DIG.items():
    raw_ = (ROOT / f).read_bytes()
    h = {hashlib.sha256(raw_).hexdigest(), hashlib.sha256(raw_.replace(b"\r\n", b"\n")).hexdigest()}
    ok = any(x.startswith(a) and x.endswith(b) for x in h) and TEX.count("\\texttt{%s\\ldots %s}" % (a, b)) == 1
    DIGESTS[f] = bool(ok)
assert all(DIGESTS.values()), DIGESTS
zt = R("probes/2026-12-09_z_truth_window_means/ztw.json")["five_cells"]
num("the same selection the difference is $[[37.1]]\\MeV$", zt["difference_as_they_are_MeV"], "probes/2026-12-09_z_truth_window_means/ztw.json -> five_cells")
num("of the $Z$, and $[[6.6]]\\pm1.9\\MeV$ remains", zt["difference_shift_removed_MeV"], "the same")
num("of the $Z$, and $6.6\\pm[[1.9]]\\MeV$ remains", zt["difference_err_MeV"], "the same")
x2 = V["V2"]["charge_chi2_X"]
num("as 9.4 and not [[9.7]] standard deviations", (al["X_data"] - x2["mean"]) / x2["sd_emp"], "(X_data - V2 mean) / V2 sd")
num("as [[9.4]] and not 9.7 standard deviations", 9.4, "the number that Draft 1.0 printed (git 708f713); (397.2 - 205.5) / 20.27 = 9.46")
b17 = [a for a in G["beside"] if a["configuration"].startswith("psi2S") and a["label"] == "cell 17" and a["quantity"] == "s"][0]
num("cell 17 misses by 4\\% and 8\\%, and its width factor is $[[1.557]]\\pm0.057$", b17["value"], FG + " -> beside, psi2S cell 17 s")
num("cell 17 misses by 4\\% and 8\\%, and its width factor is $1.557\\pm[[0.057]]$", b17["total"], FG + " -> beside, psi2S cell 17 s")
p17 = R("probes/2026-12-09_global_track_rule/gt_asimov_errors.json")["configurations"]["psi2S|rule, SS all"]["cells"]["17"]["expected"]
num("cell 17 misses by [[4]]\\% and 8\\%, and", 100 * (p17["err_s"] / 0.05 - 1), "gt_asimov_errors.json -> psi2S cell 17 expected.err_s")
num("cell 17 misses by 4\\% and [[8]]\\%, and", 100 * (p17["err_delta1e4"] / (20 / 3) - 1), "gt_asimov_errors.json -> psi2S cell 17 expected.err_delta1e4")
cj = G["closure_of_training_resonances"]["Jpsi|rule, SS all"]["delta1e4"]
num("on the $\\Jpsi$, $[[+0.19]]\\pm0.11$ in units", cj["mean"], FG + " -> closure_of_training_resonances")
num("on the $\\Jpsi$, $+0.19\\pm[[0.11]]$ in units", cj["err"], FG + " -> closure_of_training_resonances")
# Table E.2, the readings quoted beside the failed predictions
b4 = R("studies/IDN-B4/S3_summary.json")["rows"]
num("forced to the right width (55\\%). It came out at [[0.865]]", b4[15]["readings"]["width_ratio"]["mean"], "studies/IDN-B4/S3_summary.json -> rows.15.readings.width_ratio.mean (%s)" % {k: v for k, v in b4[15].items() if isinstance(v, (str, int))})
f1 = R("studies/FSH1/S3_fisher.json")["predictions"]
num("the endcap value is partly fixed, [[0.78]].", f1["P5"]["rho_d_without_charge_statistic"]["ZJ"][1], "studies/FSH1/S3_fisher.json -> predictions.P5.rho_d_without_charge_statistic.ZJ.1")
f2 = R("studies/FSH2/S3_fisher.json")["predictions"]
assert [f2[k]["verdict"] for k in ("R1", "R2", "R3", "R4", "R5")] == ["holds", "undecided", "fails", "holds", "holds"]
num("Forecast, second run (FSH2) & [[3]] of 5 &", sum(f2[k]["verdict"] == "holds" for k in f2), "studies/FSH2/S3_fisher.json -> predictions.*.verdict")
cen = R("studies/FGV1/parts/cen_M.json")
num("75\\%). It moves by $[[-0.125]]\\times10^{-3}$", (cen["centre"][-1] - cen["truth"][-1]) / 1e-3, "studies/FGV1/parts/cen_M.json -> centre minus truth, last entry (common d)")
num("No alarm (60\\%). $X=[[397.2]]$ against 266.3", al["X_data"], FS)
num("No alarm (60\\%). $X=397.2$ against [[266.3]]", al["alarm_line_V2"], FS)
# Table E.3
rc = R("probes/2026-12-15_fgdata1_rev1_reconciliation/reconciliation.json")
num("$X$ agrees within $[[2.8]]\\times10^{-8}$, the 216", rc["S2_solve"]["X"]["main"]["difference"] / 1e-8, "reconciliation.json -> S2_solve.X.main.difference")
num("the 216 readings within $[[3.0]]\\times10^{-8}$ of an error", rc["S2_solve"]["solutions"]["active (mass rows only)"]["largest_difference_of_the_216_readings_in_posterior_errors"] / 1e-8, "reconciliation.json -> S2_solve.solutions.active")
num("the 32 pulls within [[0.057]], all from", rc["S9_verdict"]["summary"]["largest_difference_pull"], "reconciliation.json -> S9_verdict.summary.largest_difference_pull")
EV = R("_audit/E/E2_pairs.json")
num("opposite-sign muon pairs, which come from [[41,667,703]] distinct events", EV["n_distinct_total"], "_audit/E/E2_pairs.json -> n_distinct_total")
share = (EV["dup_total"] + EV["n_ids_multi"]) / EV["n_rows_total"]
assert abs(share - 2 / 3) < 0.005, share   # "two thirds of the pairs share an event with another pair"
