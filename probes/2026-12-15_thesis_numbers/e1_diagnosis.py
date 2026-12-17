# -*- coding: utf-8 -*-
"""Chapters 2 and 3 of the thesis (samples, diagnosis) and Table E.1."""
import math
import statistics as st

from numcheck import R, num, row

# ---------------------------------------------------------------- samples
F = "studies/dimuon_anchor/results/ml/data_volume_and_statistics.json"
d = R(F)
num("form [[74,624,201]] opposite-sign muon pairs", d["data_volumes"]["cms_total_os_pairs"], F + " -> data_volumes.cms_total_os_pairs")
num("The sample holds [[74.6]] million opposite-sign pairs", d["data_volumes"]["cms_total_os_pairs"] / 1e6, F)
Z, J, P2 = (R("studies/%s/S3_manifest.json" % k) for k in ("ZTG1-r", "JPG2", "PSI2S"))

# ---------------------------------------------------------------- the two truths of the Z
F = "probes/2026-12-09_z_truth_window_means/ztw.json"
z = R(F)["five_cells"]
num("generator of the full simulation by $[[37.1]]\\MeV$ for the five cells", z["difference_as_they_are_MeV"], F + " -> five_cells.difference_as_they_are_MeV")
num("the five cells together differ by $[[+6.6]]\\pm1.9\\MeV$", z["difference_shift_removed_MeV"], F + " -> five_cells.difference_shift_removed_MeV")
num("the five cells together differ by $+6.6\\pm[[1.9]]\\MeV$", z["difference_err_MeV"], F + " -> five_cells.difference_err_MeV")
c = [v["difference_shift_removed_MeV"] for v in (R(F)["cells"].values() if isinstance(R(F)["cells"], dict) else R(F)["cells"])]
num("and the single cells by $[[-1.8]]$ to $+19.0\\MeV$", min(c), F + " -> cells/*/difference_shift_removed_MeV, smallest")
num("and the single cells by $-1.8$ to $[[+19.0]]\\MeV$", max(c), F + " -> cells/*/difference_shift_removed_MeV, largest")

# ---------------------------------------------------------------- the paired bench
F = "studies/otus/pilot_delphes/paired/pilot_audit.json"
a = R(F)
num("the answer is known: [[242,000]] events, in 197 runs", a["rate"]["total_events"], F + " -> rate.total_events")
num("the answer is known: 242,000 events, in [[197]] runs", a["rate"]["runs"], F + " -> rate.runs")
num("card of known resolution & [[242,000]] events", a["rate"]["total_events"], F + " -> rate.total_events")
cc = a["card_check"]
num("within $[[0.71]]\\sigma$", cc["z"]["overall"]["z_std_rel_error"], F + " -> card_check.z.overall.z_std_rel_error")
num("the others give [[0.24]] and 0.28", cc["jpsi"]["overall"]["z_std_rel_error"], F + " -> card_check.jpsi")
num("the others give 0.24 and [[0.28]]", cc["upsilon1s"]["overall"]["z_std_rel_error"], F + " -> card_check.upsilon1s")
num("resolution at $[[120]]\\sigma$", cc["misspec_z"]["overall"]["z_std_rel_error"], F + " -> card_check.misspec_z")
num("($[[138]]\\sigma$ in the other sample", cc["misspec_jpsi"]["overall"]["z_std_rel_error"], F + " -> card_check.misspec_jpsi")

F = "_audit/C/C2_identity_report.json"
r = R(F)["regions"]["jpsi"]["final_evaluation"]["reference"]
num("distance of [[0.0357]] in pair mass", r["latent_identity_mass_ks"], F + " -> regions.jpsi.final_evaluation.reference.latent_identity_mass_ks")
num("finite-sample floor is [[0.0042]]", r["latent_floor_mass_ks"], F + " -> ...latent_floor_mass_ks")
num("to within [[7]]\\% of the data width", 100 * r["latent_identity_mass_width_rel_error"], F + " -> ...latent_identity_mass_width_rel_error")
num("On [[35]] smaller evaluations", len(R(F)["regions"]["jpsi"]["epochs"]), F + " -> number of epochs")

F = "studies/otus/pilot_delphes/paired/model_on_bench.json"
b = R(F)["samples"]
j, u = b["jpsi"], b["upsilon1s"]
num("response of the model is [[20.9]] times wider", j["overall"]["model"]["width_ratio"], F + " -> samples.jpsi.overall.model.width_ratio")
num("at the $\\Ups$ [[10.2]] times", u["overall"]["model"]["width_ratio"], F + " -> samples.upsilon1s.overall.model.width_ratio")
num("mean-map error is $[[20.9]]\\,\\sigma_{\\text{ref}}$ at the $\\Jpsi$", j["overall"]["model"]["mean_map_error_over_sigma_ref"], F + " -> samples.jpsi ... mean_map_error_over_sigma_ref")
num("$\\Jpsi$ and $[[10.1]]\\,\\sigma_{\\text{ref}}$ at the $\\Ups$", u["overall"]["model"]["mean_map_error_over_sigma_ref"], F + " -> samples.upsilon1s ...")
num("is $[[-0.999]]$ at the $\\Jpsi$ and $-0.990$ at the $\\Ups$. By Equation", j["factorisation"]["conditional_mean_correlation"], F + " -> samples.jpsi.factorisation.conditional_mean_correlation")
num("is $-0.999$ at the $\\Jpsi$ and $[[-0.990]]$ at the $\\Ups$. By Equation", u["factorisation"]["conditional_mean_correlation"], F + " -> samples.upsilon1s.factorisation...")
num("correlated at $[[-0.999]]$, and the pair mass hides them", j["factorisation"]["conditional_mean_correlation"], F + " (abstract)")
num("the pair-mass response is [[0.84]] of the reference width", j["pair_mass"]["total_ratio"], F + " -> samples.jpsi.pair_mass.total_ratio")
num("at the $\\Jpsi$ and [[0.89]] at the $\\Ups$. The model has thus", u["pair_mass"]["total_ratio"], F + " -> samples.upsilon1s.pair_mass.total_ratio")
num("averaged over the [[16]] draws of the model", R(F)["draws"], F + " -> draws")
num("of the pair by $[[+0.21]]$ in logarithmic units", j["pair_pt"]["model_mean"], F + " -> samples.jpsi.pair_pt.model_mean")
num("at the $\\Jpsi$ and $[[+0.19]]$ at the $\\Ups$, about", u["pair_pt"]["model_mean"], F + " -> samples.upsilon1s.pair_pt.model_mean")
num("about $[[+24]]\\%$ and $+21\\%$", 100 * (math.exp(j["pair_pt"]["model_mean"]) - 1), F + " -> exp(model_mean) - 1")
num("about $+24\\%$ and $[[+21]]\\%$", 100 * (math.exp(u["pair_pt"]["model_mean"]) - 1), F + " -> exp(model_mean) - 1")

F = "studies/otus/outputs/cms_Joint/slice_noise_probe/slice_noise_probe.json"
s = R(F)
num("moves the mean map by $[[1.2]]\\times10^{-4}\\,\\sigma_{\\text{ref}}$", s["propagation"]["sgd_noise_accumulated_random_walk"]["delta"]["z"]["mean_map_over_sigma_ref"] / 1e-4, F + " -> propagation.sgd_noise_accumulated_random_walk.delta.z.mean_map_over_sigma_ref")
num("against a threshold of [[0.1]]. This is the output", s["criterion_sigma_ref"], F + " -> criterion_sigma_ref")
F = "_audit/IDN-B2/S2_b2.json"
s = R(F)["res"]["cands"]
num("saw none of [[27]] known distortions", len(s), F + " -> number of entries of res.cands")
num("of scale of $1\\times10^{-3}$ at [[8.5]] times its error", -s["A_p1e-3"]["probe"]["med_m"]["z"], F + " -> res.cands.A_p1e-3.probe.med_m.z")

F = "studies/otus/outputs/cms_Joint/upsilon_component_response/component_response.json"
s = R(F)
m = s["arms"]["free MLP (kneeStd)"]["priors"]["ckkwl_independent"]
num("the peak of the model is [[1.20]] times as wide", m["signal_sigma_over_cms_mev"], F + " -> arms.free MLP (kneeStd)...signal_sigma_over_cms_mev")
num("the peak in data ([[101.5]] against 84.4\\MeV)", 1000 * m["signal_component_fit"]["sigma_gev"], F + " -> ...signal_component_fit.sigma_gev")
num("the peak in data (101.5 against [[84.4]]\\MeV)", 1000 * m["signal_component_fit"]["sigma_gev"] / m["signal_sigma_over_cms_mev"], F + " -> sigma_gev over signal_sigma_over_cms_mev")
num("$\\chi^2/\\text{dof}=[[42]]$", m["signal_component_fit"]["chi2_per_dof"], F + " -> ...signal_component_fit.chi2_per_dof")
num("data fit uses [[20,000]] events", s["cms"]["n_events"], F + " -> cms.n_events")
n = s["arms"]["no map (MEANOFF)"]["priors"]["ckkwl_independent"]
num("With the mean map removed the ratio is [[0.92]]", n["signal_sigma_over_cms_mev"], F + " -> arms.no map (MEANOFF)...signal_sigma_over_cms_mev")
num("puts the $\\Ups$ peak [[81]]\\MeV{} low", -m["signal_median_minus_cms_fit_mev"], F + " -> ...signal_median_minus_cms_fit_mev")
num("with the mean map removed, [[5]]\\MeV{} high", n["signal_median_minus_cms_fit_mev"], F + " -> arms.no map (MEANOFF)...signal_median_minus_cms_fit_mev")
F = "studies/otus/outputs/cms_Joint/ppzee/pull_coverage/pull_coverage.json"
s = R(F)["reference"]
num("leaves [[0.98]] of the residual of doing nothing", s["existing_stage2_point_prediction"], F + " -> reference.existing_stage2_point_prediction (stage 1: 0.9808)")
num("the best possible correction would leave [[0.81]]", s["paired_oracle_floor"], F + " -> reference.paired_oracle_floor")

# ---------------------------------------------------------------- closed world: set-up
B4 = R("studies/IDN-B4/S3_summary.json")
B5r = R("studies/IDN-B5/S4_unpaired_runs.json")["runs"]
B5p = R("studies/IDN-B5/S2_paired_runs.json")["runs"]
B5b = R("studies/IDN-B5/S3_band.json")
B5s = {x["arch"]: x for x in R("studies/IDN-B5/S5_summary.json")["rows"]}
B6r = R("studies/IDN-B6/S4_unpaired_runs.json")["runs"]
B6b = R("studies/IDN-B6/S3_band.json")["bands"]["sym_m"]["paired"]
B6s = R("studies/IDN-B6/S5_summary.json")["rows"][0]
npar = {x["arch"]: x["n_params"] for x in B5r}
src = "studies/IDN-B5/S4_unpaired_runs.json -> runs[*].n_params"
num("with [[1,734]] (``small''), 35,718", npar["mlp_s"], src)
num("with 1,734 (``small''), [[35,718]] (``medium'')", npar["mlp_m"], src)
num("(``medium'') and [[798,726]] (``large'') parameters", npar["mlp_l"], src)
num("normalising flow with [[291,936]] parameters", npar["flow_m"], src)
num("and on the remaining [[77,165]]", B5r[0]["test"]["n"], "studies/IDN-B5/S4_unpaired_runs.json -> runs[0].test.n")
num("Every run has [[4,000]] steps", max(x["steps"] for x in B5r + B6r), "S4_unpaired_runs.json -> runs[*].steps (one value)")
num("among the twenty checks puts the line at [[4.72]]", B4["rule"]["sample_line_20"], "studies/IDN-B4/S3_summary.json -> rule.sample_line_20")
num("h = [[0.033]] + 5.233\\,s .", B5b["rule"]["size"], "studies/IDN-B5/S3_band.json -> rule.size")
num("h = 0.033 + [[5.233]]\\,s .", B5b["rule"]["scatter_factor_10"], "studies/IDN-B5/S3_band.json -> rule.scatter_factor_10")
num("Here [[0.033]] is the size that matters", B5b["rule"]["size"], "same")
num("and the factor [[5.233]] makes", B5b["rule"]["scatter_factor_10"], "same")
num("the size that matters is [[0.033]] in the ratio", B5b["rule"]["size"], "same")

# ---------------------------------------------------------------- Table 3.1
cells = ["pos_bar", "neg_bar", "pos_end", "neg_end"]


def table(runs, arch, nseeds):
    rr = [x for x in runs if x["arch"] == arch]
    assert len(rr) == nseeds, (arch, len(rr))
    out = []
    for c_ in cells:
        v = [x["test"]["width_ratio_" + c_] for x in rr]
        out += [st.mean(v), st.stdev(v)]
    out.append(st.mean([x["test"]["width_ratio"] for x in rr]))
    out.append(st.mean([x["test"]["corr_pm"] for x in rr]))
    return rr, out


dist, unp_pass, inside = [], 0, 0
for label, arch, nseeds, occ in (("MLP small & ", "mlp_s", 10, 0), ("MLP medium & ", "mlp_m", 10, 0), ("MLP large & ", "mlp_l", 10, 0),
                                 ("per-muon MLP & ", "fac_m", 10, 0), ("flow & ", "flow_m", 30, 0), ("structured & ", "sym_m", 30, 0)):
    runs = B6r if arch == "sym_m" else B5r
    s5 = B6s if arch == "sym_m" else B5s[arch]
    rr, v = table(runs, arch, nseeds)
    band = B6b if arch == "sym_m" else B5b["bands"][arch]["paired"]
    k_in = 0
    for x in rr:
        far = max(abs(x["test"]["width_ratio_" + c_] - band[c_]["center"]) / band[c_]["half"] for c_ in cells)
        dist.append(far)
        k_in += far <= 1
    assert k_in == s5["unpaired_in_band"]["k"]
    inside += k_in
    zs = [max(abs(q) for q in list(x["loss_t"].values()) + list(x["probe_z"].values()) if q is not None) for x in rr]
    unp_pass += sum(q <= B4["rule"]["sample_line_20"] for q in zs)
    row(label, [s5["paired_at_truth"]["k"], s5["paired_at_truth"]["n"], k_in, nseeds] + v,
        ("studies/IDN-B6/" if arch == "sym_m" else "studies/IDN-B5/") + "S4_unpaired_runs.json, S5_summary.json; mean and n - 1 standard deviation over seeds", occ)
num("All [[100]] unpaired runs pass the twenty sample-only checks, and none of them is inside", unp_pass, "largest of the 20 |z| per run against 4.717")
num("All [[100]] runs pass twenty checks that need no pairing", unp_pass, "the same (abstract)")
num("the closest run is at [[1.97]] and the farthest", min(dist), "distance from the band centre over its half-width, largest cell per run")
num("is at 1.97 and the farthest at [[8.4]]", max(dist), "the same")
_, fl = table(B5r, "flow_m", 30)
num("Over all muons its width ratio is [[1.033]], which", fl[8], "flow, mean over 30 runs")
num("Cell by cell it is [[13]]\\% to 31\\% too wide", 100 * (fl[0] - 1), "flow")
num("Cell by cell it is 13\\% to [[31]]\\% too wide", 100 * (fl[2] - 1), "flow")
num("in the barrel and [[12]]\\% to 18\\% too narrow in the endcap", 100 * (1 - fl[6]), "flow")
num("in the barrel and 12\\% to [[18]]\\% too narrow in the endcap", 100 * (1 - fl[4]), "flow")
corr = {a_: table(B5r, a_, 10)[1][9] for a_ in ("mlp_s", "mlp_m", "mlp_l", "fac_m")}
num("are correlated at $[[+0.83]]$ to $+0.995$ and the width", min(corr[a_] for a_ in ("mlp_s", "mlp_m", "mlp_l")), "mean over ten runs")
num("are correlated at $+0.83$ to $[[+0.995]]$ and the width", max(corr[a_] for a_ in ("mlp_s", "mlp_m", "mlp_l")), "mean over ten runs")
mw = {a_: st.mean([x["test"]["mass_width_ratio"] for x in B5r if x["arch"] == a_]) for a_ in ("mlp_s", "mlp_m", "mlp_l")}
num("comes out right, at [[0.98]] to 1.02 of the true", min(mw.values()), "runs[*].test.mass_width_ratio, mean over ten runs: %s" % {k: round(v, 4) for k, v in mw.items()})
num("comes out right, at 0.98 to [[1.02]] of the true", max(mw.values()), "the same")
num("The per-muon MLP has a correlation of [[0.15]] and is", corr["fac_m"], "mean over ten runs")
num("and is still [[33]]\\% too narrow for negative muons", 100 * (1 - table(B5r, "fac_m", 10)[1][6]), "per-muon MLP, endcap mu-")
inb = {c_: sum(abs(x["test"]["width_ratio_" + c_] - B6b[c_]["center"]) <= B6b[c_]["half"] for x in B6r) for c_ in cells}
num("inside the band in [[24]] of 30 runs and negative ones in none", inb["pos_end"], "studies/IDN-B6: runs inside per cell %s" % inb)
assert inb["neg_end"] == 0

# ---------------------------------------------------------------- Table 3.2 and the text around it
S1 = R("studies/IDN-S1/S2_injections.json")
S4 = R("studies/IDN-S1/S4_summary.json")["rows"]
C2 = R("probes/2026-12-11_idn_c2st/idn_c2st.json")
R1 = R("probes/2026-12-11_idn_c2st_rev1/idn_c2st_rev1.json")
num("By the same rule their line is $|z|=[[4.62]]$", S1["line_new"], "studies/IDN-S1/S2_injections.json -> line_new")
line = None
for k, v in C2["thresholds"].items():
    if "bonf" in k.lower() and isinstance(v, (int, float)):
        line = v
src2 = "probes/2026-12-11_idn_c2st/idn_c2st.json"
num("over 130 runs is [[4.07]]", line, src2 + " -> thresholds")
row("Line & & ", [S1["line_new"], S1["line_new"], line], "lines of the two tests")
num("the mean $z$ is $[[-0.33]]$ and none", C2["known_answers"]["K0_null_true"]["mean_z"], src2 + " -> known_answers.K0_null_true.mean_z")
num("multiplied by five, $z$ is [[103]]", C2["known_answers"]["K1_gross"]["z_auc"], src2 + " -> known_answers.K1_gross.z_auc")
for label, key, extra in (("Narrow, muons correlated (0.56) & all 0.80 & ", "I1_narrow_corr", None), ("Narrow, muons correlated (0.85) & all 0.80 & ", "I1b_narrow_corr09", None),
                          ("Moved between the charges & $\\mu^+$ 0.60, $\\mu^-$ 1.28 & ", "I2_charge", None), ("Moved between the regions & barrel 1.24, endcap 0.855 & ", "I3_region", None),
                          ("Medians apart by 0.35 widths & all 1.00 & ", "I4_median", None)):
    x = S1["rows"][key]
    new = max(abs(q) for q in x["new"]["value"].values())
    row(label, [x["old_z_max"], new, C2["injections"][key]["z_auc"], R1["injections"][key]["metrics"]["z_auc"]],
        "IDN-S1/S2_injections.json -> rows.%s; idn_c2st.json, idn_c2st_rev1.json -> injections.%s" % (key, key))
x = S1["rows"]
num("Narrow, muons correlated ([[0.56]]) & all", x["I1_narrow_corr"]["truth"]["corr_pm"], "IDN-S1/S2_injections.json -> rows.I1_narrow_corr.truth.corr_pm")
num("Narrow, muons correlated ([[0.85]]) & all", x["I1b_narrow_corr09"]["truth"]["corr_pm"], "IDN-S1/S2_injections.json -> rows.I1b_narrow_corr09.truth.corr_pm")
w = x["I2_charge"]["truth"]["width"]
num("$\\mu^+$ [[0.60]], $\\mu^-$ 1.28 &", w[0], "rows.I2_charge.truth.width %s" % w)
num("$\\mu^+$ 0.60, $\\mu^-$ [[1.28]] &", w[1], "rows.I2_charge.truth.width")
w = x["I3_region"]["truth"]["width"]
num("barrel [[1.24]], endcap 0.855 &", w[0], "rows.I3_region.truth.width %s" % w)
num("barrel 1.24, endcap [[0.855]] &", w[2], "rows.I3_region.truth.width")
num("not even a barrel that is [[24]]\\% too wide", 100 * (w[0] - 1), "rows.I3_region.truth.width")
num("with an endcap that is [[15]]\\% too narrow", 100 * (1 - w[2]), "rows.I3_region.truth.width")
rel = x["I3_region"]["new"]["rel"]
num("widens by [[4.2]]\\% only", 100 * rel["mw_bb"], "rows.I3_region.new.rel.mw_bb")


def seen(arch_list, training):
    return sum(r_["k_seen"] for r_ in S4 if r_["arch"] in arch_list and r_["training"].startswith(training))


def c2(arch_list, training, rows_, key):
    return sum(r_[key] for r_ in rows_ if r_["arch"] in arch_list and r_["training"].startswith(training))


G, G1 = C2["group_summary"], R1["group_summaries"]
K, K1 = "k_seen_bonf130", "k_seen_bonf"
mlps = ["mlp_s", "mlp_m", "mlp_l", "fac_m"]
oth = ["mlp_m", "mlp_l", "fac_m", "flow_m"]
row("Small MLP, paired & 10 runs & 0 & ", [seen(["mlp_s"], "paired"), c2(["mlp_s"], "paired", G, K), c2(["mlp_s"], "paired", G1, K1)], "IDN-S1/S4_summary.json; group summaries of the two classifier runs")
row("Other generators, paired & 50 runs & 0 & ", [seen(oth, "paired"), c2(oth, "paired", G, K), c2(oth, "paired", G1, K1)], "the same")
row("Four MLPs, unpaired & 40 runs & 0 & ", [seen(mlps, "unpaired"), c2(mlps, "unpaired", G, K), c2(mlps, "unpaired", G1, K1)], "the same")
row("Flow, unpaired & 30 runs & 0 & ", [seen(["flow_m"], "unpaired"), c2(["flow_m"], "unpaired", G, K), c2(["flow_m"], "unpaired", G1, K1)], "the same")
allu = mlps + ["flow_m"]
num("The single-muon readings see one of the [[70]] unpaired runs", sum(r_["n"] for r_ in G if r_["training"].startswith("unpaired")), "group_summary -> n")
num("The classifier sees [[69]] of them, and 70 in an", c2(allu, "unpaired", G, K), "group_summary -> k_seen_bonf130")
num("The classifier sees 69 of them, and [[70]] in an", c2(allu, "unpaired", G1, K1), "idn_c2st_rev1.json -> group_summaries.k_seen_bonf")
num("no false alarm among the [[60]] paired runs in either", sum(r_["n"] for r_ in G if r_["training"].startswith("paired")), "group_summary -> n")
assert c2(allu, "paired", G, K) == 0 and c2(allu, "paired", G1, K1) == 0
hg = {k: v["z_auc"] for k, v in R1["hgbdt_crosscheck"].items() if not k.startswith("inj::")}
hp = [v for k, v in hg.items() if "unpaired" not in k]
hu = [v for k, v in hg.items() if "unpaired" in k]
print("boosted trees:", {k: round(v, 2) for k, v in hg.items()})
num("($z$ of $[[-0.8]]$ to $+0.9$ for paired", min(hp), "idn_c2st_rev1.json -> hgbdt_crosscheck, paired representatives")
num("($z$ of $-0.8$ to $[[+0.9]]$ for paired", max(hp), "the same")
num("and $[[+14.6]]$ to $+38.7$ for unpaired training", min(hu), "idn_c2st_rev1.json -> hgbdt_crosscheck, unpaired representatives")
num("and $+14.6$ to $[[+38.7]]$ for unpaired training", max(hu), "the same")
from statistics import NormalDist
num("the one drawn for the classifier is the line for a single run, [[2.75]]", NormalDist().inv_cdf(0.997), "one-sided 99.7% quantile of a normal distribution")

# ---------------------------------------------------------------- Table E.1
for label, arch, key in (("MLP small & ", "mlp_s", "paired"), ("MLP medium & ", "mlp_m", "paired"), ("MLP large & ", "mlp_l", "paired"), ("per-muon MLP & ", "fac_m", "paired"),
                         ("flow (energy score) & ", "flow_m", "paired"), ("flow (maximum likelihood) & ", "flow_m", "paired_nll")):
    bb = B5b["bands"][arch][key]
    v = []
    for c_ in cells:
        v += [bb[c_]["center"], bb[c_]["half"]]
    row(label, v, "studies/IDN-B5/S3_band.json -> bands.%s.%s" % (arch, key), 0 if arch == "flow_m" else 1)
from scipy import stats  # noqa: E402
num("distribution with [[19]] degrees of freedom. Sharing", B4["rule"]["n_block"] - 1, "studies/IDN-B4/S3_summary.json -> rule.n_block minus 1")
assert abs(stats.t.ppf(1 - 0.0015 / 20, 19) - B4["rule"]["sample_line_20"]) < 1e-6 and abs(stats.t.ppf(1 - 0.0015 / 16, 19) - S1["line_new"]) < 1e-3

ID = R("_audit/C/C2_identity_report.json")["regions"]["jpsi"]
KS4 = ("mass_ks", "mass_w1_gev", "mass_width_rel_error", "pair_pt_ks")
ok4 = [all(x["reference"]["latent_identity_" + k] <= ID["targets"]["latent_" + k] for k in KS4) for x in ID["epochs"]]
num("On [[35]] smaller evaluations the identity", len(ok4), "_audit/C/C2_identity_report.json -> regions.jpsi.epochs, count")
num("and a distance for the pair $\\pt$, in [[8]]. At the $Z$", sum(ok4), "_audit/C/C2_identity_report.json -> regions.jpsi.epochs: the identity inside all four targets.latent_*")
