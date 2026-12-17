# -*- coding: utf-8 -*-
"""Sections 6.4 and 6.5: the gate, the twelve-parameter fit on data, the fields, validation, data, held-out resonances."""
import numpy as np
from scipy import stats

from numcheck import R, TEX, num, row

# ================================================================ Section 6.4
F = "studies/G3-r/S2_pool.json"
num("One pseudo-experiment holds [[385,185]] $Z$ pairs", R(F)["n_inF"], F + " -> n_inF")
num("$Z$ pairs and [[145,089]] $\\Jpsi$ pairs", 145089, "task_book/G3_payload/g3fit3.py line 50, SIZES.K.J")
num("Pseudo-data are made from the [[385,185]] generator-level", R(F)["n_inF"], F + " -> n_inF")
num("rule of Section~\\ref{sec:rules}: [[133]] tests on pulls", 12 * 4 + 1 + 2 * 4 + 12 * 3 + 12 * 3 + 4, "frozen text 6.4: 12x4 + 1 + 2x4 + 12x3 + 12x3 + 4")
num("each of them at [[4.24]] standard deviations", stats.norm.isf((1 - 0.997 ** (1 / 133)) / 2), "two-sided, 1 - 0.997^(1/133)")
num("so that $N=3$ gives $[[0.316]]$ and", 1 / 10 ** 0.5, "1/sqrt(1 + 9)")
num("and $N=1/3$ gives $[[0.949]]$", 1 / (1 + 1 / 9) ** 0.5, "1/sqrt(1 + 1/9)")
r4 = R("studies/G3-r/S4_runs.json")
num("gives the readings of the [[3,700]] pseudo-experiments", r4["pseudo_experiments"], "studies/G3-r/S4_runs.json -> pseudo_experiments")
F = "studies/G3-r/S9_verdict.json"
v = R(F)
k = v["kernel_world"]
assert v["G3_passed"] is True
num("twelve parameters & [[15.4]]; 11.3 in a sample", k["0e_K_zero"]["value"], F + " -> kernel_world.0e_K_zero.value")
num("twelve parameters & 15.4; [[11.3]] in a sample", k["0e_S_zero"]["value"], F + " -> kernel_world.0e_S_zero.value")
num("at most [[29.8]]\\\\ Each parameter injected", k["0e_K_zero"]["limit"], F + " -> kernel_world.0e_K_zero.limit")
c = [x for a, x in k["criterion_1"].items() if a != "merged"]
s = F + " -> kernel_world.criterion_1.*"
num("200 pulls & mean at most [[0.099]], and 0.123 along", max(abs(x["mean"]) for x in c), s + ".mean")
num("200 pulls & mean at most 0.099, and [[0.123]] along", max(abs(x["signed_mean"]) for x in c), s + ".signed_mean")
num("within $\\pm1$: [[123]] to 153;", min(x["in1"] for x in c), s + ".in1")
num("within $\\pm1$: 123 to [[153]];", max(x["in1"] for x in c), s + ".in1")
num("within $\\pm1.96$: [[185]] to 195", min(x["in196"] for x in c), s + ".in196")
num("within $\\pm1.96$: 185 to [[195]]", max(x["in196"] for x in c), s + ".in196")
far = max(abs(x["mean"]) for x in k["far_from_zero"].values() if isinstance(x, dict))
c2 = max(abs(x["mean"]) for x in k["criterion_2"].values() if isinstance(x, dict))
c3 = max(abs(y["mean_pull"]) for x in k["criterion_3"].values() if isinstance(x, dict) for y in x.values() if isinstance(y, dict))
num("50 pulls each & mean at most [[0.23]], 0.41 and 0.19", far, F + " -> kernel_world.far_from_zero.*.mean")
num("50 pulls each & mean at most 0.23, [[0.41]] and 0.19", c2, F + " -> kernel_world.criterion_2.*.mean")
num("50 pulls each & mean at most 0.23, 0.41 and [[0.19]]", c3, F + " -> kernel_world.criterion_3.*.mean_pull")
f4 = v["full_simulation"]["criterion_4"]
j = [x for x in f4.values() if x["judged"]]
num("Full simulation, [[13]] injections judged of 16", len(j), F + " -> full_simulation.criterion_4, judged")
num("Full simulation, 13 injections judged of [[16]]", len(f4), F + " -> full_simulation.criterion_4")
num("of 16 & at most [[0.15]] of the tolerance", max(abs(x["D"] - x["m"]) / x["tolerance"] for x in j), F + " -> criterion_4: |D - m| / tolerance, largest")
fm = v["forms"]
num("endcap stretch biased by [[14.6]] errors", fm["a"]["largest_mean_shift"], F + " -> forms.a.largest_mean_shift")
num("median $p=[[0.029]]$", fm["a"]["median_p"], F + " -> forms.a.median_p")
num("by more than [[0.43]] errors", max(fm[x]["largest_mean_shift"] for x in "bcd"), F + " -> forms.b, c, d: largest_mean_shift")
num("It was seen in [[30]] of 50", fm["a"]["n_p_below_0p05"], F + " -> forms.a.n_p_below_0p05")
t = R("studies/G3-r/S8_two_errors.json")["forms"]["a"]
assert 1 / 7.5 < t["amplitude"] / fm["a"]["amplitude"] < 1 / 6.5
num("while the $\\chi^2$ rises by only [[2.8]]", t["chi2_increment"], "studies/G3-r/S8_two_errors.json -> forms.a.chi2_increment (shift %.2f errors, amplitude 1/%.1f)" % (t["shift"], fm["a"]["amplitude"] / t["amplitude"]))
num("half-distance is below [[0.00707]] errors", r4["centres_taken_as_midpoints"][0]["limit"], "studies/G3-r/S4_runs.json -> centres_taken_as_midpoints.0.limit")
num("used it once, at [[0.00089]]", r4["runs"]["BEY_a"]["centre_half_distance"], "studies/G3-r/S4_runs.json -> runs.BEY_a.centre_half_distance")
assert len(r4["centres_taken_as_midpoints"]) == 1

# ================================================================ Section 6.5.1
z = R("probes/2026-12-09_global_track_rule/gt_data_z.json")["pairs_read_opposite_same"]["_glob"]
num("It leaves [[4,889,949]] $Z$ pairs", z[0], "probes/2026-12-09_global_track_rule/gt_data_z.json -> pairs_read_opposite_same._glob.0")
num("and [[1,873,172]] $\\Jpsi$ pairs", R("probes/2026-12-03_decay_point_selection/ds_data.json")["pairs_in_the_read_range"]["_rule"], "probes/2026-12-03_decay_point_selection/ds_data.json -> pairs_in_the_read_range._rule")
F = "probes/2026-11-27_jpsi_spectrum_from_data/count_cuts.json"
cc = R(F)
ab = [x for a, x in cc["cuts"].items() if a.startswith("softer >= 8 and harder >= 13")][0]
num("dropping them costs [[10.5]]\\% of the", 100 * (1 - ab["share"]), F + " -> cuts[above both steps].share")
num("$\\Jpsi$ signal (about [[202,500]] pairs)", round(cc["signal_all"] - ab["signal"], -2), F + " -> signal_all minus signal above both steps = %.1f, rounded to hundreds" % (cc["signal_all"] - ab["signal"]))
F = "probes/2026-12-03_jpsi_step_after_kernel/floor_test_by_fable.json"
fl = R(F)
num("fit from [[636.4]] to 476.1 for 336", fl["0_none"]["chi2"], F + " -> 0_none.chi2")
num("fit from 636.4 to [[476.1]] for 336", fl["0_W1"]["chi2"], F + " -> 0_W1.chi2")
F = "probes/2026-12-03_displaced_charmonium/dc_origin.json"
dc = R(F)["J/psi"]
num("In [[33.8]]\\% of the $\\Jpsi$ candidates", 100 * dc["barrel_classes_wide"]["displaced"]["share_of_the_window"], F + " -> J/psi.barrel_classes_wide.displaced.share_of_the_window")
w = dc["barrel"]["wide_with_a_decay_point"]
num("azimuth by $[[-5.27]]\\pm0.08\\MeV$", w["before"]["S_MeV"], F + " -> J/psi.barrel.wide_with_a_decay_point.before")
num("azimuth by $-5.27\\pm[[0.08]]\\MeV$", w["before"]["error_MeV"], F + " -> .before.error_MeV")
num("the difference is $[[+0.05]]\\pm0.08\\MeV$", w["after"]["S_MeV"], F + " -> .after.S_MeV")
num("the difference is $+0.05\\pm[[0.08]]\\MeV$", w["after"]["error_MeV"], F + " -> .after.error_MeV")
F = "probes/2026-12-04_fullsim_direction_curvature/fd_measure.json"
fd = R(F)
num("(record 12353, [[11,577,396]] prompt muons)", fd["cut_flow"]["kinematics_and_prompt"], F + " -> cut_flow.kinematics_and_prompt")
rp = [x["r_p_cm"] for x in fd["table"]]
num("it runs from [[7]] to 28\\,cm", min(rp), F + " -> table.*.r_p_cm")
num("it runs from 7 to [[28]]\\,cm", max(rp), F + " -> table.*.r_p_cm")
nt = R("probes/2026-12-04_network_step2_direction_term/nt_data.json")["runs"]
num("falls from [[909.6]] to 100.9 for 60 rows", nt["off_n2.0"]["chi2"][1][2], "probes/2026-12-04_network_step2_direction_term/nt_data.json -> runs.off_n2.0.chi2.1.2")
num("falls from 909.6 to [[100.9]] for 60 rows", nt["main_n2.0"]["chi2"][1][2], "... -> runs.main_n2.0.chi2.1.2")
FS = "studies/FGDATA1/S2_solve.json"
sol = R(FS)
fb = sol["solves"]["fallback_mass_only_present"]
(zp, zm, zv), (jp, jm, jv) = fb["pass2"]["chi2"]
num("with the final selection it is [[97.0]]", jv, FS + " -> solves.fallback_mass_only_present.pass2.chi2.1.2")

# ================================================================ Section 6.5.2
F = "probes/2026-12-04_phi_rows_in_the_joint_fit/pr_like_fit.json"
p = R(F)
num("then has [[1,277]] rows and 64 parameters", p["nrow"], F + " -> nrow")
num("then has 1,277 rows and [[64]] parameters", len(p["par"]), F + " -> par, length")
num("falls from [[5,390.8]] with $c=s=0$", p["hist"][0]["chi2_exact"], F + " -> hist.0.chi2_exact")
num("with $c=s=0$ to [[3,717.6]] for 1,213", p["chi2"], F + " -> chi2")
num("to 3,717.6 for [[1,213]] degrees", p["ndf"], F + " -> ndf")
B = p["blocks"]
zmix = [x for a, x in B.items() if a == "Z mean, classes 1, 2"][0]
num("$\\chi^2=[[1{,}917.0]]$ for 96 rows", zmix[0], F + " -> blocks[Z mean, classes 1, 2]")
num("$\\chi^2=1{,}917.0$ for [[96]] rows", zmix[1], F + " -> blocks[Z mean, classes 1, 2]")
num("described much better ([[64.3]] for 36 rows)", B["Z mean, class 0"][0], F + " -> blocks[Z mean, class 0]")
num("described much better (64.3 for [[36]] rows)", B["Z mean, class 0"][1], F + " -> blocks[Z mean, class 0]")
th, sg, rh = p["theta"], p["sigma"], p["sigma_over_prior"]
for lab, i, u in (("$A$ $[10^{-4}]$ & ", 0, 1e4), ("$\\kappa$ & ", 1, 1), ("$c$ $[10^{-4}]$ & ", 2, 1e4), ("$s$ $[10^{-4}]$ & ", 3, 1e4), ("$d$ $[10^{-4}]$ & ", 4, 1e4), ("$\\varepsilon$ [MeV] & ", 5, 1e3)):
    at = [m for m in range(len(TEX)) if TEX.startswith(lab, m)]
    cap = TEX.index("\\label{tab:fitphi}")
    occ = [n for n, m in enumerate(at) if m > cap][0]
    row(lab, [u * th[i], u * sg[i], rh[i], u * th[i + 6], u * sg[i + 6], rh[i + 6]], F + " -> theta, sigma, sigma_over_prior [%d, %d]" % (i, i + 6), occ)
for lab, q in (("Mean mass & ", "mean"), ("Variance & ", "variance"), ("Charge statistic & ", "charge")):
    x = [B["Z %s, class 0" % q], B["Z %s, classes 1, 2" % q], B["Z %s, class 3" % q], B["J %s" % q]]
    row(lab, [a for y in x for a in y], F + " -> blocks, " + q)
num("\\multicolumn{3}{c}{[[146.5]] / 150}", B["Z control"][0], F + " -> blocks[Z control]")
num("\\multicolumn{3}{c}{146.5 / [[150]]}", B["Z control"][1], F + " -> blocks[Z control]")
num("146.5 / 150} & [[301.8]] / 320", B["J control"][0], F + " -> blocks[J control]")
num("146.5 / 150} & 301.8 / [[320]]", B["J control"][1], F + " -> blocks[J control]")
F = "probes/2026-12-03_phi_map/map_analysis.json"
lad = R(F)["ladder"]
gen, fam = lad["F3 general per-muon map"], lad["F1 family (c, s of two groups)"]
num("$\\chi^2=[[3{,}770]]$ for 3,415 degrees", gen["chi2"], F + " -> ladder.F3.chi2")
num("$\\chi^2=3{,}770$ for [[3,415]] degrees", gen["ndf"], F + " -> ladder.F3.ndf")
num("The family gives [[15,563]] for 3,595", fam["chi2"], F + " -> ladder.F1.chi2")
num("The family gives 15,563 for [[3,595]]", fam["ndf"], F + " -> ladder.F1.ndf")

# ================================================================ Section 6.5.3
num("which makes [[9,312]] unknowns", 2 * 48 * 96 + 2 * 48, "2 x 48 x 96 + 2 x 48")
num("We report [[216]] averages", 3 * 8 + 2 * 8 * 12, "3 x 8 + 2 x 8 x 12")
rz, rj = fb["rows_z_j"]
num("has a free offset, [[387]] for the $Z$ and 62", rz[1], FS + " -> solves.*.rows_z_j")
num("has a free offset, 387 for the $Z$ and [[62]] for", rj[1], FS + " -> solves.*.rows_z_j")
F = "probes/2026-12-10_correlation_length/cl_select.json"
sc = R(F)["scan"]
L = [sc[x]["sum"] for x in ("0.5", "0.353553", "0.25", "0.176777", "0.125")]
P = ["25,572.9", "25,347.4", "25,293.2", "25,320.1", "25,393.1"]
for i in range(5):
    q = list(P)
    q[i] = "[[" + q[i] + "]]"
    num("the $\\chi^2$ of the tested rows is %s, %s, %s, %s and %s for" % tuple(q), L[i], F + " -> scan.*.sum")
num("a network is not needed for it: one with [[9,474]] weights", R("probes/2026-12-03_network_sandbox/nw_train.json")["n_weights"], "probes/2026-12-03_network_sandbox/nw_train.json -> n_weights")
num("correlation of [[0.9991]] in a closed-world test", R("probes/2026-12-03_network_chain/nc_full_worldm.json")["network_O_against_gn"]["corr"], "probes/2026-12-03_network_chain/nc_full_worldm.json -> network_O_against_gn.corr")
num("which gives [[3,985]] rows, two general maps", R("probes/2026-12-03_phi_map/map_analysis.json")["n_rows"], "probes/2026-12-03_phi_map/map_analysis.json -> n_rows")
