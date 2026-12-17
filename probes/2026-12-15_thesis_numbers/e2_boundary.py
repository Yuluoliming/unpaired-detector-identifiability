# -*- coding: utf-8 -*-
"""Chapter 4 of the thesis: resolution analysis and the Fisher forecast."""
import math
import statistics as st

from numcheck import R, num, row

ML = "studies/dimuon_anchor/results/ml/"
f = R(ML + "fisher_common_mode.json")["fixed_total"]
num("[[0.14]]--0.91\\%. A smearing common", f["a0_lo_pct"], ML + "fisher_common_mode.json -> fixed_total.a0_lo_pct")
num("0.14--[[0.91]]\\%. A smearing common", f["a0_hi_pct"], ML + "fisher_common_mode.json -> fixed_total.a0_hi_pct")
v = R(ML + "fsr_consistent_round8.json")
num("of a pair is below [[0.64]]\\%", v["fixed_total_nominal"]["sigma_c_max_pct"], ML + "fsr_consistent_round8.json -> fixed_total_nominal.sigma_c_max_pct; stated in common_mode_bound.json")
num("with a relative width of [[0.638]]\\%", v["fixed_total_nominal"]["sigma_c_max_pct"], "the same; common_mode_bound.json gives 0.638% as text")
num("lowers it from [[0.90]]\\% to 0.55\\%", 100 * st.median([x["params"]["a0"] for x in R(ML + "protocol_matched_benchmark.json")["fits"]]), ML + "protocol_matched_benchmark.json -> fits[*].params.a0, median")
num("lowers it from 0.90\\% to [[0.55]]\\%", 100 * st.median([x["params"]["a0"] for x in v["nominal"]["fits"]]), ML + "fsr_consistent_round8.json -> nominal.fits[*].params.a0, median")
s = R(ML + "fisher_error_sensitivity.json")
b4 = [s["best4_over_floor_base"], s["best4_over_floor_with_syst"]] + [R(ML + n)["best4_over_floor_with_syst"] for n in ("fisher_error_round8_nominal.json", "fisher_error_round8_variant.json")]
m4 = [s["median4_over_floor_base"], s["median4_over_floor_with_syst"]] + [R(ML + n)["median4_over_floor_with_syst"] for n in ("fisher_error_round8_nominal.json", "fisher_error_round8_variant.json")]
num("within a factor of [[1.13]] to 1.23 of the 19-cell", min(b4), ML + "fisher_error_sensitivity.json, fisher_error_round8_*.json -> best4_over_floor %s" % [round(x, 3) for x in b4])
num("within a factor of 1.13 to [[1.23]] of the 19-cell", max(b4), "the same")
num("A typical choice of four is [[32]] to 51 times worse", min(m4), "the same files -> median4_over_floor %s" % [round(x, 1) for x in m4])
num("A typical choice of four is 32 to [[51]] times worse", max(m4), "the same")
t = R(ML + "same_estimator_rerun.json")
num("The formula passes [[16]] of 20 slices", t["benchmark_table"]["family"]["out_of_sample"]["n_pass"], ML + "same_estimator_rerun.json -> benchmark_table.family.out_of_sample.n_pass")
num("The formula passes 16 of [[20]] slices", t["benchmark_table"]["family"]["out_of_sample"]["n"], "the same")
num("The network passes [[15]] of 20 if the width", t["benchmark_table"]["network_soft"]["out_of_sample"]["n_pass"], ML + "same_estimator_rerun.json -> benchmark_table.network_soft.out_of_sample.n_pass")
num("estimator of its training, and [[11]] of 20 if it is", t["benchmark_table"]["network_old"]["out_of_sample"]["n_pass"], ML + "same_estimator_rerun.json -> benchmark_table.network_old.out_of_sample.n_pass (histogram fit on both sides)")
assert t["benchmark_table"]["network_old"]["out_of_sample"]["n_pass"] == sum(t["closure_by_region"][k]["ratio_fit_fit"]["n_pass"] for k in ("psi2s", "ups1s"))
assert t["benchmark_table"]["network_soft"]["out_of_sample"]["n_pass"] == sum(t["closure_by_region"][k]["ratio_soft_fit"]["n_pass"] for k in ("psi2s", "ups1s"))
num("is used on data ([[7]] and 6 of 10 on", t["closure_by_region"]["ups1s"]["ratio_soft_fit"]["n_pass"], ML + "same_estimator_rerun.json -> closure_by_region.ups1s.ratio_soft_fit.n_pass")
num("is used on data (7 and [[6]] of 10 on", t["closure_by_region"]["ups1s"]["ratio_fit_fit"]["n_pass"], ML + "same_estimator_rerun.json -> closure_by_region.ups1s.ratio_fit_fit.n_pass")
c = R(ML + "seed40_covariance.json")
num("training seeds is [[4.3]]\\% per cell", c["per_cell_summary"]["std_pct_median"], ML + "seed40_covariance.json -> per_cell_summary.std_pct_median")
num("per cell, [[13]] times the quoted error", c["chi2"]["median_scatter_to_quoted"], ML + "seed40_covariance.json -> chi2.median_scatter_to_quoted")
num("10\\% with [[4.3]]\\% seed scatter", c["per_cell_summary"]["std_pct_median"], "the same")

# ---------------------------------------------------------------- FSH1
F1 = R("studies/FSH1/S3_fisher.json")
names = F1["scenarios"][0]["names"]


def sc(sets, q=True, floor=(3e-4, 0.03), cls="N2", prior=1.0):
    o = [x for x in F1["scenarios"] if x["groups"] == 2 and x["sets"] == sets and x["charge_statistic"] is q and x["prior_scale"] == prior
         and (sets == "Z" or (x["jpsi_class"] == cls and (x["floor_peak"], x["floor_width"]) == floor))]
    assert len(o) >= 1, (sets, q, floor, len(o))
    return o[0]


zz, zj = sc("Z"), sc("ZJ")
src = "studies/FSH1/S3_fisher.json -> scenarios[2 groups, N2, floor 3e-4 and 3%, with Q].rho_par, post_err"
scale = {"a_g0": 1e-5, "kappa_g0": 1e-2, "c_g0": 1e-5, "s_g0": 1e-5, "d_g0": 1e-4, "eps_g0": 1e-3, "a_g1": 1e-5, "kappa_g1": 1e-2, "c_g1": 1e-5, "s_g1": 1e-5, "d_g1": 1e-4, "eps_g1": 1e-3}
pr = {"a": 1e-3, "c": 1e-3, "s": 1e-3, "d": 1e-3, "eps": 1e-3, "kappa": 1}
sym = {"a": "$A_%s$", "kappa": "$\\kappa_%s$", "c": "$c_%s$", "s": "$s_%s$", "d": "$d_%s$", "eps": "$\\varepsilon_%s$"}
import re
from numcheck import TEX
for i, n in enumerate(names):
    k, g = n.rsplit("_g", 1)
    lab = re.escape(sym[k] % g)
    m = re.search(lab + r" +& \$?[\d.]+(?:\\times)?", TEX[TEX.index("\\label{tab:fsh1}"):])
    start = TEX.index("\\label{tab:fsh1}") + m.start()
    s0 = TEX[start:start + len(sym[k] % g) + 2 + (TEX[start + len(sym[k] % g):].index("&"))]
    occ = len([1 for q in re.finditer(re.escape(s0), TEX[:start])])
    row(s0, [zj["prior"][i] / pr[k], zz["rho_par"][i], zj["rho_par"][i], zj["post_err"][i] / scale[n]], src + " [" + n + "]", occ)
dc = F1["data_counts"]
num("([[5,138,589]] $Z$ pairs and", sum(dc["Z"]), "studies/FSH1/S3_fisher.json -> data_counts.Z, sum")
num("$Z$ pairs and [[1,935,573]] $\\Jpsi$ signal pairs", sum(dc["J_N2"]), "studies/FSH1/S3_fisher.json -> data_counts.J_N2, sum")
p3 = F1["predictions"]["P3"]["z_only_directions"][0]
num("open. Its $\\rho$ is [[1.000]], and", p3["rho_Z"], "studies/FSH1/S3_fisher.json -> predictions.P3.z_only_directions[0].rho_Z")
num("and [[99.99]]\\% of it lies along", 100 * p3["weight_on_a_and_eps"], "the same -> weight_on_a_and_eps")
num("closes this direction, down to $\\rho=[[0.41]]$", p3["rho_ZJ"], "the same -> rho_ZJ")
ia = names.index("a_g0")
num("lowers the error of $A_0$ from $[[7.7]]\\times10^{-5}$", zz["post_err"][ia] / 1e-5, src)
num("to $[[4.3]]\\times10^{-5}$. For $\\kappa$", zj["post_err"][ia] / 1e-5, src)
ie = names.index("eps_g0")
num("$\\varepsilon_0$ is [[0.096]] without a floor", sc("ZJ", floor=(0.0, 0.03))["rho_par"][ie], "the same, floor on the peak 0")
num("peak position, [[0.367]] with a floor", zj["rho_par"][ie], src)
num("(0.9\\MeV) and [[0.914]] with $1\\times10^{-3}$", sc("ZJ", floor=(1e-3, 0.03))["rho_par"][ie], "the same, floor on the peak 1e-3")
num("$3\\times10^{-4}$ ([[0.9]]\\MeV) and 0.914", 3e-4 * 3096.9, "3e-4 of the J/psi mass, 3096.9 MeV")
lo, hi = None, None
for x in F1["scenarios"]:
    if x["groups"] == 2 and x["sets"] == "ZJ" and x["prior_scale"] == 1.0 and x.get("targets"):
        if x["charge_statistic"] and x["jpsi_class"] == "N2" and (x["floor_peak"], x["floor_width"]) == (3e-4, 0.03):
            tg = x["targets"]
t0 = {x["pt"]: x["curvature"] for x in tg if x["group"] == 0}
num("from $[[4.9]]\\times10^{-4}$ at 100\\GeV{}", t0[100.0] / 1e-4, "studies/FSH1/S3_fisher.json -> scenarios[base].targets, group 0, curvature")
num("to $[[4.9]]\\times10^{-3}$ at 1\\,TeV in the barrel", t0[1000.0] / 1e-3, "the same")

# ---------------------------------------------------------------- FSH2
F2 = R("studies/FSH2/S3_fisher.json")


def s2(sets, binning, q, sq=0.0):
    o = [x for x in F2["scenarios"] if (x["sets"], x["binning"], x["charge_statistic"], x["sigma_q"]) == (sets, binning, q, sq)]
    assert len(o) == 1
    return o[0]


i0, i1 = names.index("d_g0"), names.index("d_g1")


def comb(x, sign):
    C = x["post_cov"]
    return math.sqrt(C[i0][i0] + C[i1][i1] + 2 * sign * C[i0][i1])


src2 = "studies/FSH2/S3_fisher.json -> scenarios[Z, %s, %s]"
a, b = s2("Z", "merged", False), s2("Z", "split", False)
row("Bins of cell and azimuth & 0.999 & ", [a["d_same"]["2"], comb(a, -1) / 1e-3, comb(a, +1) / 1e-3], src2 % ("merged", "mass only"))
num("Bins of cell and azimuth & [[0.999]] & 1.000", a["d_opposite"]["2"], src2 % ("merged", "mass only"))
row("The same, with classes & 0.016 & ", [b["d_same"]["2"], comb(b, -1) / 1e-5, comb(b, +1) / 1e-3], src2 % ("split", "mass only"))
num("The same, with classes & [[0.016]] & 0.889", b["d_opposite"]["2"], src2 % ("split", "mass only"))
c, d = s2("Z", "merged", True), s2("Z", "split", True)
row("Bins of cell and azimuth & 0.106 & ", [c["rho_par"][i1], comb(c, -1) / 1e-4, c["post_err"][i0] / 1e-4, c["post_err"][i1] / 1e-4], src2 % ("merged", "with Q"))
num("Bins of cell and azimuth & [[0.106]] & 0.035", c["rho_par"][i0], src2 % ("merged", "with Q"))
row("The same, with classes & 0.065 & ", [d["rho_par"][i1], comb(d, -1) / 1e-5, d["post_err"][i0] / 1e-4, d["post_err"][i1] / 1e-4], src2 % ("split", "with Q"))
num("The same, with classes & [[0.065]] & 0.017", d["rho_par"][i0], src2 % ("split", "with Q"))
row("$\\rho$ of $d_0$ & 0.074 & ", [s2("ZJ", "split", True, q)["rho_par"][i0] for q in (3e-4, 1e-3, 3e-3)], "studies/FSH2/S3_fisher.json -> scenarios[ZJ, split, with Q, sigma_q]")
num("$\\rho$ of $d_0$ & [[0.074]] & 0.124", s2("ZJ", "split", True, 1e-4)["rho_par"][i0], "studies/FSH2/S3_fisher.json -> scenarios[ZJ, split, with Q, sigma_q 1e-4]")
num("fixes the difference of the two offsets to $[[7.0]]\\times10^{-5}$", comb(b, -1) / 1e-5, src2 % ("split", "mass only"))
num("barrel and endcap to $[[7.0]]\\times10^{-5}$ and leaves", comb(b, -1) / 1e-5, src2 % ("split", "mass only (abstract)"))
num("common direction is [[0.889]] with two", b["d_same"]["2"], src2 % ("split", "mass only"))
num("noise and [[0.930]] with one", b["d_same"]["1"], src2 % ("split", "mass only"))
num("fixes both offsets, to $[[1.3]]\\times10^{-4}$ each", d["post_err"][i0] / 1e-4, src2 % ("split", "with Q"))
assert round(d["post_err"][i1] / 1e-4, 1) == 1.3
num("the $\\rho$ of $d_0$ is [[0.326]] with both", s2("ZJ", "split", True, 1e-3)["rho_par"][i0], "studies/FSH2/S3_fisher.json -> scenarios[ZJ, split, with Q, sigma_q 1e-3]")
it = F2["intrinsic"]["error_from_sample_size"]
num("baseline is known to $[[7.6]]\\times10^{-4}$ (barrel)", it[0] / 1e-4, "studies/FSH2/S3_fisher.json -> intrinsic.error_from_sample_size")
num("(barrel) and $[[9.4]]\\times10^{-4}$ (endcap)", it[1] / 1e-4, "the same")
