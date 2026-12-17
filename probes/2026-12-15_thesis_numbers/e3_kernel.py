# -*- coding: utf-8 -*-
"""Chapter 5 and Sections 6.1 to 6.3 of the thesis: the kernel, the gap, single-parameter injections."""
import statistics as st

import numpy as np

from numcheck import R, TEX, num, row

# ---------------------------------------------------------------- selection of the kernel
F = "studies/otus_fastsim/verify/T7b/S11_decision/pass1.json"
p = R(F)["metrics"]
num("measures across [[40]] kinematic cells, the", p["N4"]["C1"]["n_cells"], F + " -> metrics.N4.C1.n_cells")
num("structure in [[8]] of 8 groups, and the lookup", p["N4"]["C2"]["n_groups_pass"], F + " -> metrics.N4.C2.n_groups_pass")
num("criterion in [[9]] and 10 of the 40 cells", p["N4"]["C1"]["n_cells_exceed_f3"], F + " -> metrics.N4.C1.n_cells_exceed_f3")
num("criterion in 9 and [[10]] of the 40 cells", p["N4"]["C1"]["n_cells_exceed_f5"], F + " -> metrics.N4.C1.n_cells_exceed_f5")
num("and the table in [[2]] and 2. All twelve", p["B0e"]["C1"]["n_cells_exceed_f3"], F + " -> metrics.B0e.C1")
num("and the table in 2 and [[2]]. All twelve", p["B0e"]["C1"]["n_cells_exceed_f5"], F + " -> metrics.B0e.C1")
assert p["B0e"]["C2"]["n_groups_pass"] == 0
F = "studies/otus_fastsim/verify/T7b/S1_caliber_effect.json"
b = R(F)["n_rows_12353"]["Bprime"]
tot = b["train"] + b["val"] + b["test"]
num("(record 12353) & [[14,005,788]] matched muons", tot, F + " -> n_rows_12353.Bprime, train + val + test")
num("The kernel is built from [[14.0]] million matched", tot / 1e6, "the same")
num("The response kernel comes from [[14.0]] million matched muons of CMS full simulation, and the data enter through fields on a fine grid", tot / 1e6, "the same (abstract)")

# ---------------------------------------------------------------- the map
F = "_audit/FND5e/S2_maps.json"
m = R(F)
Z = R("_audit/FND5e-r/S3_zpairs.json")
num("with a total $\\chi^2$ of [[14,681]] for 88", Z["phi"]["before"]["chi2_flat_total"], "_audit/FND5e-r/S3_zpairs.json -> phi.before.chi2_flat_total")
c1 = Z["phi"]["before"]["anti_c1"]
num("lies between $[[14]]\\times10^{-4}$ and $37\\times10^{-4}$", min(c1) / 1e-4, "_audit/FND5e-r/S3_zpairs.json -> phi.before.anti_c1")
num("lies between $14\\times10^{-4}$ and $[[37]]\\times10^{-4}$", max(c1) / 1e-4, "the same")
best = m["fits"]["K"]["48x96"]["G_VAL"]
num("$G=[[36{,}291]]$", best, F + " -> fits.K.48x96.G_VAL")
loss = [m["fits"]["K"][k]["G_VAL"] - m["fits"]["S"][k]["G_VAL"] for k in m["fits"]["K"]]
num("at every resolution, by [[2,300]] to 4,214,", min(loss), F + " -> G_VAL of K minus S, smallest of 8 resolutions")
num("at every resolution, by 2,300 to [[4,214]],", max(loss), "the same, largest (48x96)")
num("lowers the gain by [[465]], so", -m["sym"]["G_VAL"], F + " -> sym.G_VAL")
num("On [[347,067]] muons between", m["low"]["n"], F + " -> low.n")
num("a gain of $[[+605]]$ and the", m["low"]["G_K"], F + " -> low.G_K")
num("$\\pt$-independent one $[[-8{,}120]]$", m["low"]["G_S"], F + " -> low.G_S")
num("judged on [[1.34]] million validation muons", m["n_VAL_minus_blocks"] / 1e6, F + " -> n_VAL_minus_blocks")
cm = m["chosen_map"]
num("is $[[2.0]]\\times10^{-3}$ in the barrel and four times", cm["rms_Bp"] / 1e-3, F + " -> chosen_map.rms_Bp (the other half: %.4f)" % cm["rms_Bm"])
num("in four ranges of $\\eta$: [[8.6]] and 8.0 in the two endcaps", cm["rms_Em"] / 1e-3, F + " -> chosen_map.rms_Em")
num("in four ranges of $\\eta$: 8.6 and [[8.0]] in the two endcaps", cm["rms_Ep"] / 1e-3, F + " -> chosen_map.rms_Ep")
num("in the two endcaps, [[2.1]] and 2.0 in the two halves", cm["rms_Bm"] / 1e-3, F + " -> chosen_map.rms_Bm")
num("in the two endcaps, 2.1 and [[2.0]] in the two halves", cm["rms_Bp"] / 1e-3, F + " -> chosen_map.rms_Bp")
num("and the largest is $[[-51]]$ in the outermost", -cm["max_abs"] / 1e-3, F + " -> chosen_map.max_abs")
A0 = [v["A_d"] / 1e-4 for v in Z["mass_mod"]["before"].values()]
A1 = [v["A_d"] / 1e-4 for v in Z["mass_mod"]["after"].values()]
sz = "_audit/FND5e-r/S3_zpairs.json -> mass_mod.%s.*.A_d"
num("falls from $([[19]]$--$30)\\times10^{-4}$", min(A0), sz % "before")
num("falls from $(19$--$[[30]])\\times10^{-4}$", max(A0), sz % "before")
num("to $([[0.5]]$--$1.5)\\times10^{-4}$", min(A1), sz % "after")
num("to $(0.5$--$[[1.5]])\\times10^{-4}$", max(A1), sz % "after")
num("the $\\chi^2$ at the muon level from [[14,681]] to 129", Z["phi"]["before"]["chi2_flat_total"], "_audit/FND5e-r/S3_zpairs.json -> phi.before.chi2_flat_total")
num("the $\\chi^2$ at the muon level from 14,681 to [[129]]", Z["phi"]["after"]["chi2_flat_total"], "_audit/FND5e-r/S3_zpairs.json -> phi.after.chi2_flat_total")
bb = Z["pairs"]["BB"]
sp = "_audit/FND5e-r/S3_zpairs.json -> pairs.BB"
num("from $[[0.0120]]\\pm0.0028$ to", bb["corr_before"], sp)
num("from $0.0120\\pm[[0.0028]]$ to", bb["e_corr_before"], sp)
num("to $[[0.0009]]\\pm0.0028$. The mass", bb["corr_after"], sp)
num("to $0.0009\\pm[[0.0028]]$. The mass", bb["e_corr_after"], sp)
num("resolution narrows by $[[2.28]]\\pm0.11\\%$", -Z["res"]["merged"]["dres"], "_audit/FND5e-r/S3_zpairs.json -> res.merged.dres")
num("resolution narrows by $2.28\\pm[[0.11]]\\%$", Z["res"]["merged"]["e_dres"], "_audit/FND5e-r/S3_zpairs.json -> res.merged.e_dres")
assert bb["n"] == 139571

# ---------------------------------------------------------------- Table 5.1
F = "_audit/FND5f-r/S3_closure.json"
S = R(F)["samples"]
num("generator muons of [[438,168]] validation $Z$ pairs through", S["FS"]["n_events"], F + " -> samples.FS.n_events")
num("The generator muons of the [[438,168]] validation pairs", S["FS"]["n_events"], F)
row("full simulation & --- & --- & --- & ", [S["FS"]["pairs"]["BB"]["corr"], S["FS"]["pairs"]["BB"]["e_corr"]], F + " -> samples.FS.pairs.BB")
for lab, k in (("existing table & ", "Oe"), ("rebuilt table plus map & ", "Op"), ("existing table plus map& ", "On"), ("rebuilt table, no map & ", "Ox")):
    x = S[k]
    cells = [x["res"][c]["rel68"] for c in ("4", "8", "9", "13", "14", "19")]
    row(lab, [x["res"]["merged"]["rel68"], x["res"]["merged"]["e_rel68"], min(cells), max(cells), x["phi"]["chi2_vs_FS"], x["pairs"]["BB"]["corr"], x["pairs"]["BB"]["e_corr"]],
        F + " -> samples.%s.res, phi.chi2_vs_FS, pairs.BB" % k)
num("but a mass peak [[2.0]]\\% too wide", S["On"]["res"]["merged"]["rel68"], F + " -> samples.On.res.merged.rel68")
num("higher than in full simulation by $[[0.10]]\\pm0.03$ percentage", S["Op"]["res"]["merged"]["df3"], F + " -> samples.Op.res.merged.df3")
num("higher than in full simulation by $0.10\\pm[[0.03]]$ percentage", S["Op"]["res"]["merged"]["e_df3"], F + " -> samples.Op.res.merged.e_df3")

# ---------------------------------------------------------------- Section 5.4
F = "_audit/FND5j/S2_v3.json"
d = R(F)["z"]["diff"]
num("puts $[[0.210]]\\pm0.010$ points too many", d["Op-FS"]["far"], F + " -> z.diff.Op-FS.far")
num("puts $0.210\\pm[[0.010]]$ points too many", d["Op-FS"]["e_far"], F + " -> z.diff.Op-FS.e_far")
num("reduce this to $[[0.029]]\\pm0.008$", d["Kt-FS"]["far"], F + " -> z.diff.Kt-FS.far")
num("reduce this to $0.029\\pm[[0.008]]$", d["Kv-FS"]["e_far"], F + " -> z.diff.Kv-FS.e_far (Kt: %.4f)" % d["Kt-FS"]["e_far"])
F = "_audit/FND5h/S2_val.json"
h = R(F)
op = h["samples"]["Op"]
num("by $[[-2.3]]\\pm0.7$ to $-6.7\\pm2.0$ percentage", op["5"]["slope"], F + " -> samples.Op.5.slope")
num("by $-2.3\\pm[[0.7]]$ to $-6.7\\pm2.0$ percentage", op["5"]["e_slope"], F + " -> samples.Op.5.e_slope")
num("by $-2.3\\pm0.7$ to $[[-6.7]]\\pm2.0$ percentage", op["9"]["slope"], F + " -> samples.Op.9.slope")
num("by $-2.3\\pm0.7$ to $-6.7\\pm[[2.0]]$ percentage", op["9"]["e_slope"], F + " -> samples.Op.9.e_slope")
num("points between [[18.9]] and 102\\GeV. A closure", h["pt_edges"][5], F + " -> pt_edges[5]")
num("points between 18.9 and [[102]]\\GeV. A closure", h["pt_edges"][10], F + " -> pt_edges[10]")
F = "_audit/FND5m/S2_groups.json"
g = R(F)
u = g["n"]["used"]
for k, t in (("W1", "([[7.3]], 7.8, 4.0 and 2.7 million muons). The half-bin"), ("W2", "(7.3, [[7.8]], 4.0 and 2.7 million muons). The half-bin"),
             ("W3", "(7.3, 7.8, [[4.0]] and 2.7 million muons). The half-bin"), ("TT", "(7.3, 7.8, 4.0 and [[2.7]] million muons). The half-bin")):
    num(t, u[k] / 1e6, F + " -> n.used." + k)
for k, t in (("W1", "simulation & [[7.3]], 7.8, 4.0 and 2.7 million muons &"), ("W2", "simulation & 7.3, [[7.8]], 4.0 and 2.7 million muons &"),
             ("W3", "simulation & 7.3, 7.8, [[4.0]] and 2.7 million muons &"), ("TT", "simulation & 7.3, 7.8, 4.0 and [[2.7]] million muons &")):
    num(t, u[k] / 1e6, F + " -> n.used." + k)
L = R("_audit/FND5l/S2_cands.json")["sets"]
num("with every bin inside ([[10]] of 10 in $W$ + 1 jet", L["W1"]["summary"]["Sc"]["nG1"], "_audit/FND5l/S2_cands.json -> sets.W1.summary.Sc.nG1 of %d bins" % len(L["W1"]["summary"]["B"]))
num("in $W$ + 1 jet, [[11]] of 11 in the others", L["W2"]["summary"]["Sc"]["nG1"], "_audit/FND5l/S2_cands.json -> sets.W2, W3, TT: %s" % [L[k]["summary"]["Sc"]["nG1"] for k in ("W2", "W3", "TT")])
r = g["ranges"]
t = "Between 13.5 and 37\\GeV{} the excess is $%s\\pm%s\\%%$, $%s\\pm%s\\%%$ and $%s\\pm%s\\%%$ for $W$"
v = ["0.34", "0.06", "0.32", "0.06", "0.62", "0.10"]
raw = [r["W1"]["none"]["mid"]["obs"], r["W1"]["none"]["mid"]["e_obs"], r["W2"]["none"]["mid"]["obs"], r["W2"]["none"]["mid"]["e_obs"], r["W3"]["none"]["mid"]["obs"], r["W3"]["none"]["mid"]["e_obs"]]
for i in range(6):
    vv = list(v)
    vv[i] = "[[" + v[i] + "]]"
    num(t % tuple(vv), raw[i], F + " -> ranges.W*.none.mid.obs, e_obs")
num("jets and $[[1.23]]\\pm0.12\\%$ for", r["TT"]["none"]["mid"]["obs"], F + " -> ranges.TT.none.mid.obs")
num("jets and $1.23\\pm[[0.12]]\\%$ for", r["TT"]["none"]["mid"]["e_obs"], F + " -> ranges.TT.none.mid.e_obs")
num("Between [[13.5]] and 37\\GeV{} the excess", h["pt_edges"][4], "_audit/FND5h/S2_val.json -> pt_edges[4]")
num("Between 13.5 and [[37]]\\GeV{} the excess", h["pt_edges"][7], "_audit/FND5h/S2_val.json -> pt_edges[7]")
pu = [r[s]["PV"][k]["pred"] - r[s]["none"][k]["pred"] for s in ("W1", "W2", "W3", "TT") for k in ("mid", "hi")]
num("changes the width by [[0.17]]--0.19\\%", min(pu), F + " -> ranges.*.PV.pred minus none.pred, 13.5 to 102 GeV")
num("changes the width by 0.17--[[0.19]]\\%", max(pu), "the same")
iso = [g["grel"][s]["iso03"]["midhi"][-1] for s in g["grel"]]
num("isolation above 0.5 are [[1.8]]--3.1\\%", min(iso), F + " -> grel.*.iso03.midhi, last group")
num("isolation above 0.5 are 1.8--[[3.1]]\\%", max(iso), "the same")

# ---------------------------------------------------------------- Section 5.5, Table 5.2
F = "studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json"
e = R(F)["resonances"]["z"]["sensitivity"]["M1"]
num("at $[[0.791]]\\pm0.018$; we kept", e["S_res"], F + " -> resonances.z.sensitivity.M1.S_res")
num("at $0.791\\pm[[0.018]]$; we kept", e["S_res_err"], F + " -> resonances.z.sensitivity.M1.S_res_err")
G, O, Q = (R("_audit/%s" % k)["diff"] for k in ("FND5g/S3_paired.json", "FND5o/S2_paired.json", "FND5q/S2_paired.json"))


def vals(x, T=True):
    v = [x["rel_sigma"], x["e_sigma"], 1000 * x["d_mu"], 1000 * x["e_mu"], x["rel_W"], x["e_W"]]
    return v + ([x["d_T"], x["e_T"]] if T else [])


for lab, x, s, occ in (("existing table & ", G["Oe-FS"], "FND5g Oe-FS", 1), ("rebuilt table plus map & ", G["Op-FS"], "FND5g Op-FS", 1), ("existing table plus map & ", G["On-FS"], "FND5g On-FS", 0),
                       ("rebuilt table, no map & ", G["Ox-FS"], "FND5g Ox-FS", 1), ("installed, all events & ", Q["Ks-FS"], "FND5q Ks-FS", 0), ("installed, two-muon events &", Q["Ksn-FSn"], "FND5q Ksn-FSn", 0)):
    row(lab, vals(x["merged"]), "_audit/%s -> diff.merged" % s, occ)
for lab, k in (("rebuilt + map $-$ existing & ", "Op-Oe"), ("existing + map $-$ rebuilt + map & ", "On-Op"), ("rebuilt, no map $-$ rebuilt + map & ", "Ox-Op")):
    row(lab, vals(G[k]["merged"], False), "_audit/FND5g/S3_paired.json -> diff.%s.merged" % k)
num("existing table by $[[0.46]]\\pm0.13\\%$ and", G["Op-Oe"]["merged"]["rel_sigma"], "_audit/FND5g -> diff.Op-Oe.merged.rel_sigma")
num("existing table by $0.46\\pm[[0.13]]\\%$ and", G["Op-Oe"]["merged"]["e_sigma"], "_audit/FND5g -> diff.Op-Oe.merged.e_sigma")
num("closure in $\\sigma$ is $[[-0.67]]\\pm0.84\\%$", Q["Ksn-FSn"]["merged"]["rel_sigma"], "_audit/FND5q -> diff.Ksn-FSn.merged.rel_sigma")
num("closure in $\\sigma$ is $-0.67\\pm[[0.84]]\\%$", Q["Ksn-FSn"]["merged"]["e_sigma"], "_audit/FND5q -> diff.Ksn-FSn.merged.e_sigma")
num("precision of about [[0.8]]\\% in $\\sigma$ and 0.16\\%", G["Op-FS"]["merged"]["e_sigma"], "_audit/FND5g -> diff.Op-FS.merged.e_sigma")
num("precision of about 0.8\\% in $\\sigma$ and [[0.16]]\\%", G["Op-FS"]["merged"]["e_W"], "_audit/FND5g -> diff.Op-FS.merged.e_W")
W = R("studies/IDN-B4/S1_checks.json")

# ---------------------------------------------------------------- Section 6.1
F = "_audit/FND5p/S2_z.json"
z = R(F)
mu = z["sim"]["central"]["merged"]["N2"]["mu"] - z["data"]["central"]["merged"]["N2"]["mu"]
emu = (z["sim"]["sd"]["merged"]["N2"]["e_mu"] ** 2 + z["data"]["sd"]["merged"]["N2"]["e_mu"] ** 2) ** 0.5
num("full simulation by $[[0.129]]\\pm0.007\\GeV$", mu, F + " -> sim minus data, central.merged.N2.mu")
num("full simulation by $0.129\\pm[[0.007]]\\GeV$", emu, F + " -> sd.merged.N2.e_mu in quadrature")
dos = z["dos"]["merged"]
num("width is larger by $[[5.48]]\\pm0.98\\%$", dos["N2_N2"]["value"], F + " -> dos.merged.N2_N2")
num("width is larger by $5.48\\pm[[0.98]]\\%$", dos["N2_N2"]["err"], F + " -> dos.merged.N2_N2")
num("difference grows to $[[6.80]]\\pm0.92\\%$", dos["all_all"]["value"], F + " -> dos.merged.all_all")
num("difference grows to $6.80\\pm[[0.92]]\\%$", dos["all_all"]["err"], F + " -> dos.merged.all_all")
F = "studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json"
q = R(F)["q2_ratios"]["by_eta_sign"]
fw = q["negative_eta_forward_eta0"]["ratios"] + [v for k, vv in q.items() if k.startswith("positive") for v in vv["ratios"]]
num("of the peak in simulation is [[2]] to 9 times that in data", min(fw), F + " -> q2_ratios.by_eta_sign, forward: %s" % [round(x, 2) for x in fw])
num("of the peak in simulation is 2 to [[9]] times that in data", max(fw), "the same")

# ---------------------------------------------------------------- Section 6.3
F = "_audit/FND6b/S4_eval.json"
i = R(F)
sl = i["C3"]["slopes"]
num("of $[[0.994]]\\pm0.015$, $0.995\\pm0.017$ and $0.990\\pm0.010$", sl["A"]["slope"], F + " -> C3.slopes.A")
num("of $0.994\\pm[[0.015]]$, $0.995\\pm0.017$ and $0.990\\pm0.010$", sl["A"]["e_slope"], F + " -> C3.slopes.A")
num("of $0.994\\pm0.015$, $[[0.995]]\\pm0.017$ and $0.990\\pm0.010$", sl["kappa"]["slope"], F + " -> C3.slopes.kappa")
num("of $0.994\\pm0.015$, $0.995\\pm[[0.017]]$ and $0.990\\pm0.010$", sl["kappa"]["e_slope"], F + " -> C3.slopes.kappa")
num("of $0.994\\pm0.015$, $0.995\\pm0.017$ and $[[0.990]]\\pm0.010$", sl["c_all"]["slope"], F + " -> C3.slopes.c_all")
num("of $0.994\\pm0.015$, $0.995\\pm0.017$ and $0.990\\pm[[0.010]]$", sl["c_all"]["e_slope"], F + " -> C3.slopes.c_all")
num("deviations are [[1.01]], 1.07 and 1.06", i["C2"]["A"]["sd"], F + " -> C2.A.sd")
num("deviations are 1.01, [[1.07]] and 1.06", i["C2"]["kappa"]["sd"], F + " -> C2.kappa.sd")
num("deviations are 1.01, 1.07 and [[1.06]]", i["C2"]["c_all"]["sd"], F + " -> C2.c_all.sd")
num("fixes the scale to $[[7]]\\times10^{-5}$, the stretch", i["stats"]["N0"]["A"]["sigma_stat"] / 1e-5, F + " -> stats.N0.A.sigma_stat")
num("the stretch to [[1.1]]\\% and $c$ to", 100 * i["stats"]["N0"]["kappa"]["sigma_stat"], F + " -> stats.N0.kappa.sigma_stat")
num("and $c$ to $[[1]]\\times10^{-4}$. The constant", i["stats"]["N0"]["c_all"]["sigma_stat"] / 1e-4, F + " -> stats.N0.c_all.sigma_stat")
num("the error of $c$ in one pseudo-experiment, $[[1.0]]\\times10^{-4}$", i["stats"]["N0"]["c_all"]["sigma_stat"] / 1e-4, F + " -> stats.N0.c_all.sigma_stat")
w = R("_audit/FND6b-r/S4_eval.json")["wide"]
num("is positive in [[28]] of 50 pseudo-experiments", w["n_positive"], "_audit/FND6b-r/S4_eval.json -> wide.n_positive")
num("pseudo-experiments and negative in [[22]]", w["n"] - w["n_positive"], "_audit/FND6b-r/S4_eval.json -> wide.n - n_positive")
F = "_audit/FND6c/S3_eval.json"
s = R(F)
assert len(s["response"]) == 12 and all(x["pass"] for x in s["response"].values())
cl = s["closure"]
num("$A=([[-8.2]]\\pm5.4)\\times10^{-5}$", cl["A"]["theta_hat"] / 1e-5, F + " -> closure.A.theta_hat")
num("$A=(-8.2\\pm[[5.4]])\\times10^{-5}$", cl["A"]["err"] / 1e-5, F + " -> closure.A.err")
num("$\\kappa=([[+0.7]]\\pm1.0)\\%$", 100 * cl["kappa"]["theta_hat"], F + " -> closure.kappa")
num("$\\kappa=(+0.7\\pm[[1.0]])\\%$", 100 * cl["kappa"]["err"], F + " -> closure.kappa")
num("$c=([[-5.8]]\\pm6.5)\\times10^{-5}$", cl["c_all"]["theta_hat"] / 1e-5, F + " -> closure.c_all")
num("$c=(-5.8\\pm[[6.5]])\\times10^{-5}$", cl["c_all"]["err"] / 1e-5, F + " -> closure.c_all")

GA = R("_audit/FND5b/S3_paired.json")["diff"]["O-FS"]["merged"]
GF = "_audit/FND5b/S3_paired.json -> diff.O-FS.merged."
num("its $\\sigma$ is $[[1.61]]\\pm0.82\\%$ and its $W$", -GA["rel_sigma"], GF + "rel_sigma")
num("its $\\sigma$ is $1.61\\pm[[0.82]]\\%$ and its $W$", GA["e_sigma"], GF + "e_sigma")
num("and its $W$ $[[1.58]]\\pm0.15\\%$ below full", -GA["rel_W"], GF + "rel_W")
num("and its $W$ $1.58\\pm[[0.15]]\\%$ below full", GA["e_W"], GF + "e_W")
