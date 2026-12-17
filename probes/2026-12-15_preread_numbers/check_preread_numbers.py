# -*- coding: utf-8 -*-
"""Every number in the sentences of otus_dimuon_preread.tex that were edited on 2026-12-15, against its source.

Each entry is (tex fragment, printed text of the number, value computed from the stored artifact, decimals).
An entry passes when the fragment occurs exactly once in the tex, contains the printed number, and the
source value rounds to it.  Nothing is written outside this folder.

Known answer (written before the first run): the same function must fail when the source value is moved by
one unit of the last printed digit (checked on every entry, "shifted value is caught").
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
R = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
TEX = (ROOT / "paper/preread/otus_dimuon_preread.tex").read_text(encoding="utf-8")

solve = R("studies/FGDATA1/S2_solve.json")
verdict = R("studies/FGDATA1/S9_verdict.json")
null_file = R("probes/2026-12-15_preread_numbers/v2_null_blocks.json")
null = null_file["blocks"]
fz = R("probes/2026-12-15_preread_numbers/frozen_spectra.json")["frozen"]
rec = R("probes/2026-12-15_fgdata1_rev1_reconciliation/reconciliation.json")
draws = R("probes/2026-12-15_fgdata1_rev1_reconciliation/draws.json")["readings"]
unp = R("studies/IDN-B5/S4_unpaired_runs.json")["runs"]
pai = R("studies/IDN-B5/S2_paired_runs.json")["runs"]
pai6 = R("studies/IDN-B6/S2_paired_runs.json")["runs"]
band = R("studies/IDN-B5/S3_band.json")["bands"]
c2st = R("probes/2026-12-11_idn_c2st/idn_c2st.json")
hgb = R("probes/2026-12-11_idn_c2st_rev1/idn_c2st_rev1.json")["hgbdt_crosscheck"]
asi = R("probes/2026-12-09_global_track_rule/gt_asimov_errors.json")["configurations"]
npz = np.load(ROOT / "probes/2026-12-15_preread_numbers/frozen_spectra.npz")

KEYS = ("width_ratio_pos_bar", "width_ratio_neg_bar", "width_ratio_pos_end", "width_ratio_neg_end")
mean = lambda arch, k: float(np.mean([r["test"][k] for r in unp if r["arch"] == arch]))
sd = lambda arch, k: float(np.std([r["test"][k] for r in unp if r["arch"] == arch], ddof=1))


def at_truth(r):                                     # half width h = 0.033 + 5.233 s of the ten paired runs, around one
    g = [x for x in pai if x["arch"] == r["arch"] and x["training"] == r["training"]]
    return all(abs(r["test"][k] - 1) <= 0.033 + 5.233 * np.std([x["test"][k] for x in g], ddof=1) for k in KEYS)


def closest_flow():
    b = band["flow_m"]["paired"]
    cells = ("pos_bar", "neg_bar", "pos_end", "neg_end")
    return min(max(abs(r["test"]["width_ratio_" + c] - b[c]["center"]) / b[c]["half"] for c in cells)
               for r in unp if r["arch"] == "flow_m")


def ratio(reg, a, b):
    e = npz[reg + "|edges"]
    c = 0.5 * (e[1:] + e[:-1])
    k = (c >= a) & (c < b)
    return float(npz[reg + "|os"][k].sum() / npz[reg + "|muN"][k].sum())


def test(conf, label, q, pool="tests"):
    x = [t for t in verdict[pool] if t["configuration"].startswith(conf) and t["label"] == label and t["quantity"] == q]
    assert len(x) == 1, (conf, label, q, len(x))
    return x[0]


worst = lambda rr: [100 * max(abs(r["test"][k] - 1) for k in KEYS) for r in rr]
hw = lambda reg, m: 100 * abs(fz[reg]["half_width_model_over_data_minus_1"][m])
w2 = lambda reg, m: fz[reg]["W2sq_MeV2"][m]
far = lambda reg, m: 100 * max(abs(v - 1) for v in fz[reg]["data_over_model_in_window"][m])
gs = {(g["arch"], g["training"]): g for g in c2st["group_summary"]}
unpaired = [g for (a, tr), g in gs.items() if tr == "unpaired"]
hz = {k: v["z_auc"] for k, v in hgb.items()}
hp = [z for k, z in hz.items() if "unpaired" not in k and "paired" in k]
hu = [z for k, z in hz.items() if "unpaired" in k]
rowsz, rowsj = solve["solves"]["fallback_mass_only_present"]["rows_z_j"]
X = solve["alarm_and_charge"]["X_data"]
p17 = asi["psi2S|rule, SS all"]["cells"]["17"]["expected"]
d17 = [r for r in draws if r["reading"] == "psi2S cell 17 s"][0]["FGDATA1"]
Xn = [null_file["X"]]
ycomb = test("Ups", "combined, judged cells", "delta")
pcomb = test("psi2S", "combined, judged cells", "delta")
y4 = test("Ups", "combined, four barrel cells (2, 3, 7, 8)", "s", "beside")
b17 = test("psi2S", "cell 17", "s", "beside")

E = []
pr_is = lambda s: s.strip() == "+0.165"
add = lambda frag, printed, value, dec, src: E.append((frag, printed, float(value), dec, src))

F = "The closest normalizing flow lies 0.97 half-widths beyond the band edge."
add(F, "0.97", closest_flow() - 1, 2, "IDN-B5 S4, S3")
F = r"Paired controls meet truth tolerances in 39/50 energy-score runs and 10/10 maximum-likelihood flow runs"
add(F, "39/50", sum(at_truth(r) for r in pai if r["training"] == "paired"), 0, "IDN-B5 S2")
add(F, "10/10", sum(at_truth(r) for r in pai if r["training"] == "paired_nll"), 0, "IDN-B5 S2")
F = r"yet it is 13\%--31\% too wide in the barrel and 12\%--18\% too narrow in the endcap"
for pr, k, s in (("13", KEYS[0], 1), ("31", KEYS[1], 1), ("18", KEYS[2], -1), ("12", KEYS[3], -1)):
    add(F, pr, 100 * s * (mean("flow_m", k) - 1), 0, "IDN-B5 S4")
F = r"Event MLPs also correlate the two muons at $+0.83$ to $+0.995$ (means per architecture)."
cor = [float(np.mean([r["test"]["corr_pm"] for r in unp if r["arch"] == a])) for a in ("mlp_s", "mlp_m", "mlp_l")]
add(F, "+0.83", min(cor), 2, "IDN-B5 S4")
add(F, "+0.995", max(cor), 3, "IDN-B5 S4")
for arch, name in (("mlp_s", "Event MLP-S"), ("mlp_m", "Event MLP-M"), ("mlp_l", "Event MLP-L"), ("fac_m", "Per-muon MLP"), ("flow_m", "Normalizing flow")):
    line = [l for l in TEX.splitlines() if l.startswith(name + " &")]
    assert len(line) == 1, name
    for col, k in zip(line[0].split("&")[4:8], KEYS):
        m, s = col.replace("$", "").replace("\\\\", "").split(r"\pm")
        add(line[0], m.strip(), mean(arch, k), 2, "IDN-B5 S4, table I")
        add(line[0], s.strip(), sd(arch, k), 2, "IDN-B5 S4, table I")
F = r"finds 69/70 of these above the Bonferroni 99.7\% limit over 130 models ($z_{\mathrm{AUC}} = 4.07$; same counts at the single-model limit of 2.75 drawn in the figure)."
add(F, "69/70", sum(g["k_seen_bonf130"] for g in unpaired), 0, "idn_c2st.json")
add(F, "69/70", sum(g["k_seen_single"] for g in unpaired), 0, "idn_c2st.json")
add(F, "4.07", c2st["thresholds"]["z_bonf130_997"], 2, "idn_c2st.json")
add(F, "2.75", c2st["thresholds"]["z_single_997"], 2, "idn_c2st.json")
F = r"with $z_{\mathrm{AUC}} = -0.8$ to $+0.9$ for the paired groups and $+14.6$ to $+38.7$ for the unpaired ones."
assert len(hp) == 6 and len(hu) == 5, (len(hp), len(hu), list(hz))
add(F, "-0.8", min(hp), 1, "idn_c2st_rev1.json"); add(F, "+0.9", max(hp), 1, "idn_c2st_rev1.json")
add(F, "+14.6", min(hu), 1, "idn_c2st_rev1.json"); add(F, "+38.7", max(hu), 1, "idn_c2st_rev1.json")
F = r"With a free offset per row group (387 for the $Z$, 62 for the $\Jpsi$)"
add(F, "387", rowsz[1], 0, "S2_solve.json"); add(F, "62", rowsj[1], 0, "S2_solve.json")
F = r"its 32 held-out pulls differ by at most 0.06"
add(F, "0.06", rec["S9_verdict"]["summary"]["largest_difference_pull"], 2, "reconciliation.json")
add(F, "32", len(rec["S9_verdict"]["tests"]), 0, "reconciliation.json")
F = r"we have $X_{\mathrm{data}} = 397.2$, which is $+9.7$ null standard deviations above the null mean of 205.5 and above the alarm threshold of 266.3."
add(F, "397.2", X, 1, "S2_solve.json")
add(F, "+9.7", (X - Xn[0]["null_mean"]) / Xn[0]["null_sd"], 1, "v2_null_blocks.json")
add(F, "205.5", Xn[0]["null_mean"], 1, "v2_null_blocks.json")
add(F, "266.3", solve["alarm_and_charge"]["alarm_line_V2"], 1, "S2_solve.json")
F = r"($\chi^2 = 3{,}459.0$ for $3{,}948$ $\phi$-rows with 387 group offsets)"
add(F, "3{,}459.0", null["Z phi rows"]["data_adopted"], 1, "v2_null_blocks.json")
add(F, "3{,}948", rowsz[0], 0, "S2_solve.json"); add(F, "387", rowsz[1], 0, "S2_solve.json")
F = r"($97.0$ for 60 rows against a 200-replica null of $43 \pm 9$)"
add(F, "97.0", null["J/psi group variances"]["data_adopted"], 1, "v2_null_blocks.json")
add(F, "43", null["J/psi group variances"]["null_mean"], 0, "v2_null_blocks.json")
add(F, "9$", null["J/psi group variances"]["null_sd"], 0, "v2_null_blocks.json")
F = r"differ from one by up to $27\%$ at the $\Jpsi$ and $8\%$ at the $Z$; the 68\% half-widths are too narrow by 8.0\% and 3.1\%."
add(F, "27", far("Jpsi", "kernel_alone"), 0, "frozen_spectra.json"); add(F, r"$8\%$", far("Z", "kernel_alone"), 0, "frozen_spectra.json")
add(F, "8.0", hw("Jpsi", "kernel_alone"), 1, "frozen_spectra.json"); add(F, "3.1", hw("Z", "kernel_alone"), 1, "frozen_spectra.json")
F = r"the half-widths agree to 0.9\% at the $\Jpsi$ and 0.3\% at the $Z$."
add(F, "0.9", hw("Jpsi", "fields"), 1, "frozen_spectra.json"); add(F, "0.3", hw("Z", "fields"), 1, "frozen_spectra.json")
F = r"an excess of 2\%--4\% on the two shoulders of the $\Jpsi$ peak and the 1\% excess at $97$--$101$~GeV on the $Z$."
add(F, r"2\%", 100 * (ratio("Jpsi", 2.94, 3.02) - 1), 0, "frozen_spectra.npz, 2.94-3.02 GeV")
add(F, r"4\%", 100 * (ratio("Jpsi", 3.18, 3.24) - 1), 0, "frozen_spectra.npz, 3.18-3.24 GeV")
add(F, r"1\% excess", 100 * (ratio("Z", 97, 101) - 1), 0, "frozen_spectra.npz")
F = r"a peak pull of $+1.96$ on combined $\Ups$ peak shift $\delta$."
add(F, "+1.96", ycomb["pull"], 2, "S9_verdict.json")
F = r"with statistical errors alone the largest of the 32 pulls is $+3.34$, below 3.91."
add(F, "+3.34", max((t["pull_stat_only"] for t in verdict["tests"]), key=abs), 2, "S9_verdict.json")
add(F, "32", len(verdict["tests"]), 0, "S9_verdict.json"); add(F, "3.91", verdict["line"], 2, "S9_verdict.json")
F = r"Combined $\psitwo$ gives $\delta = (+1.01 \pm 0.78_{\mathrm{tot}})\times 10^{-4}$ and width ratio $s = 1.006 \pm 0.025$."
add(F, "+1.01", pcomb["value"], 2, "S9_verdict.json"); add(F, "0.78", pcomb["total"], 2, "S9_verdict.json")
x = test("psi2S", "combined, judged cells", "s"); add(F, "1.006", x["value"], 3, "S9_verdict.json"); add(F, "0.025", x["total"], 3, "S9_verdict.json")
F = r"Combined $\Ups$ gives $\delta = (+1.19 \pm 0.52_{\mathrm{tot}})\times 10^{-4}$ against the $+0.165\times 10^{-4}$ generator-pole expectation and $s = 0.999 \pm 0.020$."
add(F, "+1.19", ycomb["value"], 2, "S9_verdict.json"); add(F, "0.52", ycomb["total"], 2, "S9_verdict.json"); add(F, "+0.165", ycomb["expectation"], 3, "S9_verdict.json")
x = test("Ups", "combined, judged cells", "s"); add(F, "0.999", x["value"], 3, "S9_verdict.json"); add(F, "0.020", x["total"], 3, "S9_verdict.json")
F = r"Across the four barrel cells this tightens to $s = 0.9977 \pm 0.0076$."
add(F, "0.9977", y4["value"], 4, "S9_verdict.json"); add(F, "0.0076", y4["total"], 4, "S9_verdict.json")
F = r"the bare kernel misses held-out half-widths by 7.5\% at $\psitwo$ and 5.4\% at $\Ups$"
add(F, "7.5", hw("psi2S", "kernel_alone"), 1, "frozen_spectra.json"); add(F, "5.4", hw("Ups", "kernel_alone"), 1, "frozen_spectra.json")
F = r"bring $\psitwo$ and $\Ups$ within 1.0\% and 0.5\% of the data half-widths, and with a free yield for each line the counts in the $\Upsilon(2S)$ and $\Upsilon(3S)$ peak windows agree to 0.6\% and 0.1\%."
add(F, "1.0", hw("psi2S", "fields"), 1, "frozen_spectra.json"); add(F, "0.5", hw("Ups", "fields"), 1, "frozen_spectra.json")
L = verdict["upsilon_lines_side_by_side"]
add(F, "0.6", 100 * abs(L["Y2S"]["peak_window_rel_diff"]), 1, "S9_verdict.json"); add(F, "0.1", 100 * abs(L["Y3S"]["peak_window_rel_diff"]), 1, "S9_verdict.json")
F = r"Cell~17 misses the cut by only 4\% in $s$ and 8\% in $\delta$, and it returns $s = 1.557 \pm 0.057$ (pull $+9.8$; in 11 of the 20 posterior draws this fit ends within 0.01 of its upper limit of 1.6), while $\Ups$ in the same cell gives $s = 0.962 \pm 0.078$."
add(F, r"4\%", 100 * (p17["err_s"] / 0.05 - 1), 0, "gt_asimov_errors.json"); add(F, r"8\%", 100 * (p17["err_delta1e4"] / (20 / 3) - 1), 0, "gt_asimov_errors.json")
add(F, "1.557", b17["value"], 3, "S9_verdict.json"); add(F, "0.057", b17["total"], 3, "S9_verdict.json"); add(F, "+9.8", b17["pull"], 1, "S9_verdict.json")
x = test("Ups", "cell 17", "s"); add(F, "0.962", x["value"], 3, "S9_verdict.json"); add(F, "0.078", x["total"], 3, "S9_verdict.json")
at_limit = sum(v > 1.59 for v in d17)                # the fit's own flag: within 0.01 of the limit
add(F, "11", at_limit, 0, "draws.json"); add(F, "20", len(d17), 0, "draws.json")
line = [l for l in TEX.splitlines() if l.startswith(r"$\Ups$ 4-barrel $s$")]
assert len(line) == 1
for pr, v, dec in (("0.9977", y4["value"], 4), ("0.0041", y4["stat"], 4), ("0.0016", y4["posterior"], 4), ("0.0076", y4["total"], 4), ("-0.55", y4["pull_stat_only"], 2), ("-0.30", y4["pull"], 2)):
    add(line[0], pr, v, dec, "S9_verdict.json, table III")
for start, conf, q, dec in ((r"$\psitwo$ 6-cell $\delta$", "psi2S", "delta", 2), (r"$\psitwo$ 6-cell $s$", "psi2S", "s", 3),
                            (r"$\Ups$ 8-cell $\delta$", "Ups", "delta", 2), (r"$\Ups$ 8-cell $s$", "Ups", "s", 3)):
    line = [l for l in TEX.splitlines() if l.startswith(start)]
    assert len(line) == 1, (start, len(line))
    c = [x.replace("$", "").replace("\\\\", "").strip() for x in line[0].split("&")[1:]]
    x = test(conf, "combined, judged cells", q)
    for pr, v, dd in zip(c, (x["value"], x["expectation"], x["stat"], x["posterior"], x["total"], x["pull_stat_only"], x["pull"]),
                         (dec, 3 if pr_is(c[1]) else dec, dec, dec, dec, 2, 2)):
        add(line[0], pr, v, dd, "S9_verdict.json, table III")
F = r"and with it their median is 3.8\%)"
add(F, "3.8", np.median(worst(pai) + worst(pai6)), 1, "IDN-B5 S2, IDN-B6 S2")
F = r"reduces $W_2^2$ from $9.76~\mathrm{MeV}^2$ to $0.175~\mathrm{MeV}^2$ at the $\Jpsi$, which is 56 times less than the bare kernel, from $8{,}384~\mathrm{MeV}^2$ to $52.8~\mathrm{MeV}^2$ at the $Z$ (159 times lower), from $5.31~\mathrm{MeV}^2$ to $0.146~\mathrm{MeV}^2$ at the $\psitwo$ (36 times lower; 3.7 times the $0.040~\mathrm{MeV}^2$ Poisson floor), and from $24.1~\mathrm{MeV}^2$ to $1.28~\mathrm{MeV}^2$ at the $\Ups$ (19 times lower;"
for reg, a, da, b, db, r in (("Jpsi", "9.76", 2, "0.175", 3, "56"), ("Z", "8{,}384", 0, "52.8", 1, "159"), ("psi2S", "5.31", 2, "0.146", 3, "36"), ("Ups", "24.1", 1, "1.28", 2, "19")):
    add(F, a, w2(reg, "kernel_alone"), da, "frozen_spectra.json"); add(F, b, w2(reg, "fields"), db, "frozen_spectra.json")
    add(F, r, w2(reg, "kernel_alone") / w2(reg, "fields"), 0, "frozen_spectra.json")
add(F, "3.7", w2("psi2S", "fields") / w2("psi2S", "poisson_floor_median"), 1, "frozen_spectra.json"); add(F, "0.040", w2("psi2S", "poisson_floor_median"), 3, "frozen_spectra.json")
F = r"what is left is mainly the $1.12$~MeV peak shift"
add(F, "1.12", 1e-4 * ycomb["value"] * 9460.3, 2, "S9_verdict.json, delta x 9460.3 MeV")
F = r"the fine grid reduces $W_2^2$ by 1.6--15 times compared to the twelve-parameter model"
q = [w2(r, "twelve_parameters") / w2(r, "fields") for r in fz]
add(F, "1.6", min(q), 1, "frozen_spectra.json"); add(F, "15", max(q), 0, "frozen_spectra.json")
F = r"A residual offset of $\sim 1.1$~MeV ($+1.2\times 10^{-4}$) near the $\Ups$"
add(F, "1.1", 1e-4 * ycomb["value"] * 9460.3, 1, "S9_verdict.json"); add(F, "+1.2", ycomb["value"], 1, "S9_verdict.json")
F = r"is limited by its prior ($6\times 10^{-3}$ to $4.5\times 10^{-2}$, depending on the prior)."
add(F, "6", 1e3 * (1000 / 45) * 2.801e-4, 0, "(1000/45) x 2.801e-4, present prior")
add(F, "4.5", 1e2 * (1000 / 45) * solve["alarm_and_charge"]["prior_sd_common_d_C"], 1, "(1000/45) x prior C of S2_solve.json")

# ---- the minor items of the referee list, edited later on 2026-12-15
nt = R("probes/2026-12-04_network_step2_direction_term/nt_data.json")["runs"]
evx = R("probes/2026-12-10_row_event_selection/ev_extra.json")["c"]["Z"]["all"]
bench = R("studies/otus/pilot_delphes/paired/model_on_bench.json")["samples"]
same = R("studies/dimuon_anchor/results/ml/same_estimator_rerun.json")["benchmark_table"]
rho = solve["active_posterior"]["rho_33"]
F = r"with two peaks at the clamp of the mean map; its nominal width is 20.9 times the reference at the $\Jpsi$ and 10.2 times at the $\Ups$."
add(F, "20.9", bench["jpsi"]["overall"]["model"]["width_ratio"], 1, "model_on_bench.json"); add(F, "10.2", bench["upsilon1s"]["overall"]["model"]["width_ratio"], 1, "model_on_bench.json")
F = r"a five-parameter formula passes 16 of 20 slices and a neural network 15 of 20 (11 of 20 if its width is read with the estimator used on data), with a scatter of 4.3\% per cell between training seeds."
add(F, "16", same["family"]["out_of_sample"]["n_pass"], 0, "same_estimator_rerun.json"); add(F, "15", same["network_soft"]["out_of_sample"]["n_pass"], 0, "same_estimator_rerun.json")
add(F, "20", same["family"]["out_of_sample"]["n"], 0, "same_estimator_rerun.json"); add(F, "11", same["network_old"]["out_of_sample"]["n_pass"], 0, "same_estimator_rerun.json"); add(F, "4.3", R("studies/dimuon_anchor/results/ml/seed40_covariance.json")["per_cell_summary"]["std_pct_median"], 1, "seed40_covariance.json")
F = r"The smallest relative mass width in any cell, 0.638\% at the $\Ups$, is a ceiling on any smearing common to the two muons."
add(F, "0.638", 100 * R("studies/dimuon_anchor/results/ml/fisher_common_mode.json")["premise"]["sigma_c_max"], 3, "fisher_common_mode.json")
F = r"on data the fine-grid fields give 0.056--0.085 for the scale and 0.042--0.064 for $K$."
add(F, "0.056", min(rho[:8]), 3, "S2_solve.json"); add(F, "0.085", max(rho[:8]), 3, "S2_solve.json"); add(F, "0.042", min(rho[8:16]), 3, "S2_solve.json"); add(F, "0.064", max(rho[8:16]), 3, "S2_solve.json")
F = r"group-variance $\chi^2$ from 909.6 to 100.9 for 60 rows, without any free parameter; with the global-track rule it is 97.0."
add(F, "909.6", nt["off_n2.0"]["chi2"][1][2], 1, "nt_data.json"); add(F, "100.9", nt["main_n2.0"]["chi2"][1][2], 1, "nt_data.json"); add(F, "97.0", null["J/psi group variances"]["data_adopted"], 1, "v2_null_blocks.json")
F = r"gives an $O$ field correlated at $r = 0.9991$ with the Gauss--Newton map"
add(F, "0.9991", R("probes/2026-12-03_network_chain/nc_full_worldm.json")["network_O_against_gn"]["corr"], 4, "nc_full_worldm.json")
F = r"In 33.8\% of our barrel $\Jpsi$ candidates, the measured decay length exceeds five times its uncertainty."
add(F, "33.8", 100 * R("probes/2026-12-03_displaced_charmonium/dc_origin.json")["J/psi"]["barrel_classes_wide"]["displaced"]["share_of_the_window"], 1, "dc_origin.json")
F = r"the 68\% half-width of the $Z$ peak is $4.79$~GeV, against $2.91$~GeV in the nominal selection."
add(F, "4.79", evx["X_A"]["halfwidth"], 2, "ev_extra.json"); add(F, "2.91", evx["M"]["halfwidth"], 2, "ev_extra.json")
largest = max((t["pull"] for t in verdict["tests"]), key=abs)
F = r"passed the frozen limit of 3.91 total uncertainties (largest: 1.96), giving combined width ratios of $1.006 \pm 0.025$ at $\psitwo$ and $0.999 \pm 0.020$ at $\Ups$."
add(F, "3.91", verdict["line"], 2, "S9_verdict.json"); add(F, "1.96", largest, 2, "S9_verdict.json")
F = r"checks still pass the frozen limit of 3.91 total uncertainties. The maximum pull is $+1.96$"
add(F, "3.91", verdict["line"], 2, "S9_verdict.json"); add(F, "+1.96", largest, 2, "S9_verdict.json")

# sentences corrected after the read by an independent reader (15 December, evening)
cls = R("probes/2026-12-15_fgdata1_rev1_reconciliation/reconciliation.json")["S2_solve"]["X_by_class_REV1"]
F = r"with $\chi^2 = 204.0$ for 64 rows if the softer muon is below $30$~GeV and 94.7 for 51 rows if it is above, against 46.4 for 52 and 52.1 for 42 at lower pair $\pt$."
for pr, key, what, dec in (("204.0", "soft<30,pair>=12", "chi2", 1), ("64", "soft<30,pair>=12", "rows", 0), ("94.7", "soft>=30,pair>=12", "chi2", 1), ("51", "soft>=30,pair>=12", "rows", 0),
                           ("46.4", "soft>=30,pair<12", "chi2", 1), ("52", "soft>=30,pair<12", "rows", 0), ("52.1", "soft<30,pair<12", "chi2", 1), ("42", "soft<30,pair<12", "rows", 0)):
    add(F, pr, cls[key][what], dec, "reconciliation.json X_by_class_REV1")
top = [t["class_name"] for t in solve["alarm_and_charge"]["top_10_charge_rows"]]
F = r"8 are in boosted pairs and 9 have a softer muon under $30$~GeV."
add(F, "8", sum("pair hi" in t for t in top), 0, "S2_solve.json top_10_charge_rows"); add(F, "9", sum("soft lo" in t for t in top), 0, "S2_solve.json top_10_charge_rows")
mv = R("probes/2026-12-10_section9_rows/rs_read.json")["row_C_event_selection"]["evg2"]["moves"]
F = r"the momentum scale moves by at most 0.46 posterior standard deviations in any $\eta$ bin, and $K$ increases by 1.2 to 3.8."
add(F, "0.46", max(abs(v) for v in mv[:8]), 2, "rs_read.json"); add(F, "1.2", min(mv[16:24]), 1, "rs_read.json"); add(F, "3.8", max(mv[16:24]), 1, "rs_read.json")
f2 = [x for x in R("studies/FSH2/S3_fisher.json")["scenarios"] if (x["sets"], x["binning"], x["charge_statistic"], x["sigma_q"]) == ("Z", "split", False, 0.0)]
assert len(f2) == 1
i0, i1 = 4, 10                                       # d of the barrel and of the endcap
C = f2[0]["post_cov"]
F = r"the $Z$ mass alone determines the barrel--endcap curvature difference $d_0 - d_1$ to $7.0\times 10^{-5}$."
add(F, "7.0", float(np.sqrt(C[i0][i0] + C[i1][i1] - 2 * C[i0][i1])) / 1e-5, 1, "S3_fisher.json, Z alone, bins split by charge region, mass only")
F = r"moves the mean map by only $1.2\times 10^{-4}\,\sigma_{\mathrm{ref}}$, so it is not a likely cause"
add(F, "1.2", R("studies/otus/outputs/cms_Joint/slice_noise_probe/slice_noise_probe.json")["propagation"]["sgd_noise_accumulated_random_walk"]["delta"]["z"]["mean_map_over_sigma_ref"] / 1e-4, 1, "slice_noise_probe.json")

# the sentences that were not edited: their numbers, most of them through the thesis check (raw values of the same files)
TR = R("probes/2026-12-15_thesis_numbers/check_thesis_numbers.json")["rows"]


def T(printed, sub):                                 # the raw value behind a number of the thesis, found by its printed form and its source
    v = sorted({r["value"] for r in TR if r["printed"] == printed and sub in r["source"] and r["value"] is not None})
    assert len(v) == 1, (printed, sub, v)
    return v[0]


import glob
VIA = "through check_thesis_numbers.json: "
t = lambda frag, printed, sub, dec, pr=None, scale=1.0: add(frag, printed, T(pr or printed, sub) * scale, dec, VIA + sub)
s5 = {r["arch"]: r for r in R("studies/IDN-B5/S5_summary.json")["rows"] if r["arch"] != "flow_m"}
s5["flow_m"] = [r for r in R("studies/IDN-B5/S5_summary.json")["rows"] if r["arch"] == "flow_m"][0]
s6 = R("studies/IDN-B6/S5_summary.json")["rows"][0]
in5, n5 = sum(r["unpaired_in_band"]["k"] for r in s5.values()), sum(r["unpaired_in_band"]["n"] for r in s5.values())
pass5 = sum(r["unpaired_sample"]["n_pass"] for r in s5.values())
seen = sum(g["k_seen_bonf130"] for g in unpaired)
pgroups = [g for (a, tr), g in gs.items() if tr.startswith("paired")]
falsep = sum(g["k_seen_bonf130"] for g in pgroups)
npair = sum(1 for m in c2st["models"] if m["training"].startswith("paired"))
Xd, Xl = X, solve["alarm_and_charge"]["alarm_line_V2"]
w56 = worst(unp) + worst(R("studies/IDN-B6/S4_unpaired_runs.json")["runs"])
b6u = R("studies/IDN-B6/S4_unpaired_runs.json")["runs"]
med = [float(np.median(worst([r for r in unp if r["arch"] == a]))) for a in ("mlp_s", "mlp_m", "mlp_l", "fac_m", "flow_m")] + [float(np.median(worst(b6u)))]
for F in (r"Without pairing, 0/70 runs of five free architectures and 0/30 runs of a structured per-muon generator fell",
          r"0/70 unrestricted runs and 0/30 structured per-muon runs are inside the single-muon acceptance."):
    add(F, "0/70", in5, 0, "IDN-B5 S5"); add(F, "70", n5, 0, "IDN-B5 S5"); add(F, "0/30", s6["unpaired_in_band"]["k"], 0, "IDN-B6 S5"); add(F, "30", s6["unpaired_in_band"]["n"], 0, "IDN-B6 S5")
F = r"a held-out classifier found 69/70 of those unpaired runs while getting 0/60 false positives"
add(F, "69/70", seen, 0, "idn_c2st.json"); add(F, "0/60", falsep, 0, "idn_c2st.json"); add(F, "60", npair, 0, "idn_c2st.json")
t(r"excluded a twelve-parameter fit ($\chi^2 = 1{,}917/96$).", "1{,}917", "pr_like_fit", 0, "1{,}917.0")
t(r"with a statistic of $\chi^2 = 1{,}917/96$.", "1{,}917", "pr_like_fit", 0, "1{,}917.0")
t(r"rows give $\chi^2 = 1{,}917.0$ for 96 rows", "1{,}917.0", "pr_like_fit", 1)
t(r"residuals up to $\pm 350$~MeV", "350", "pr_like_fit.npz", 0)
for F in (r"charge-asymmetry check ($X = 397.2$ vs.\ $266.3$ limit)", r"charge alarm ($X = 397.2 > 266.3$) withholds", r"triggers the charge check (with $X = 397.2 > 266.3$)"):
    add(F, "397.2", Xd, 1, "S2_solve.json"); add(F, "266.3", Xl, 1, "S2_solve.json")
add(r"Attributing $X = 397.2$ needs probes", "397.2", Xd, 1, "S2_solve.json"); add(r"$X_{\mathrm{alarm}} = 266.3$, which lies three null widths", "266.3", Xl, 1, "S2_solve.json")
t(r"provides $74.6\times 10^6$ opposite-sign", "74.6", "data_volume_and_statistics", 1)
t(r"The analysis uses $74.6\times 10^6$ CMS pairs divided into 19", "74.6", "data_volume_and_statistics", 1)
for F in (r"along with $14.0\times 10^6$ truth-matched", r"collisions together with $14.0\times 10^6$ matched", r"stochastic kernel from $14.0\times 10^6$ matched"):
    t(F, "14.0", "S1_caliber_effect", 1)
t(r"uses 242,000 paired Delphes", "242,000", "pilot_audit", 0); t(r"events from 197 detector-card runs", "197", "pilot_audit", 0)
t(r"study uses 385,185 truth and reconstructed pairs", "385,185", "G3-r/S2_pool", 0); t(r"holding out 77,165 pairs for testing", "77,165", "S4_unpaired_runs", 0)
t(r"on the 385,185-pair $Z$ sample", "385,185", "G3-r/S2_pool", 0); t(r"supervised runs (385,185-pair $Z$ simulation", "385,185", "G3-r/S2_pool", 0)
t(r"$73.0\times 10^6$ PYTHIA~8.318 $Z$ events", "73.0", "ZTG1-r/S3_manifest.json -> totals.part.events", 1, "73,000,000", 1e-6)
F = r"and $2.5\times 10^8$ decay-only events each for"
t(F, "2.5", "JPG2/S3_manifest", 1); t(F, "2.5", "PSI2S/S3_manifest", 1); add(F, "2.5", R("probes/2026-11-29_upsilon_gen/upsilon_sample.json")["events"] / 1e8, 1, "upsilon_sample.json")
F = r"keeps $4.89\times 10^6$ $Z$ pairs in $77$--$105$~GeV and $1.87\times 10^6$ $\Jpsi$ pairs in data."
t(F, "4.89", "gt_data_z.json", 2, "4,889,949", 1e-6); t(F, "1.87", "ds_data.json", 2, "1,873,172", 1e-6)
rule = R("studies/IDN-B5/S3_band.json")["rule"]
F = r"$h = 0.033 + 5.233\,s$"
add(F, "0.033", rule["size"], 3, "IDN-B5 S3"); add(F, "5.233", rule["scatter_factor_10"], 3, "IDN-B5 S3")
F = r"The value $5.233 = 4.989\sqrt{1.1}$ ensures"
add(F, "5.233", rule["scatter_factor_10"], 3, "IDN-B5 S3"); add(F, "4.989", rule["scatter_factor_10"] / np.sqrt(1.1), 3, "IDN-B5 S3 over sqrt(1.1)")
F = r"mass $\chi^2$ from 636.4 to 476.1 for 336 degrees"
t(F, "636.4", "floor_test_by_fable", 1); t(F, "476.1", "floor_test_by_fable", 1)
F = r"in azimuth from $-5.27 \pm 0.08$~MeV to $+0.05 \pm 0.08$~MeV."
t(F, "-5.27", "dc_origin", 2); t(F, "0.08", "dc_origin.json -> .before.error", 2); t(F, "+0.05", "dc_origin", 2); t(F, "0.08", "dc_origin.json -> .after.error", 2)
F = r"the number of $Z$ candidates increases by 20.1\% and the number of $\Jpsi$ candidates increases by 42.0\%."
t(F, "20.1", "ev_rows_full", 1); t(F, "42.0", "ev_rows_full", 1)
t(r"generating card within $0.71\sigma$", "0.71", "pilot_audit", 2)
F = r"a wrong resolution card at $120$--$138\sigma$"
t(F, "120", "pilot_audit", 0); t(F, "138", "pilot_audit", 0)
F = r"The mean-map residuals are $20.9\,\sigma_{\mathrm{ref}}$ at the $\Jpsi$ and $10.1\,\sigma_{\mathrm{ref}}$ at the $\Ups$."
t(F, "20.9", "samples.jpsi ... mean_map_error_over_", 1); t(F, "10.1", "samples.upsilon1s ...", 1)
F = r"with correlation $-0.999$ at the $\Jpsi$ and $-0.990$ at the $\Ups$."
t(F, "-0.999", "samples.jpsi.factorisation", 3); t(F, "-0.990", "samples.upsilon1s.factorisation", 3)
F = r"the pair-mass width is 0.84 of the reference at the $\Jpsi$ and 0.89 at the $\Ups$, while the pair $\pt$ shifts by $+24\%$ at the $\Jpsi$ and $+21\%$ at the $\Ups$."
t(F, "0.84", "samples.jpsi.pair_mass", 2); t(F, "0.89", "samples.upsilon1s.pair_mass", 2); t(F, "+24", "model_on_bench.json -> exp(model_mean)", 0); t(F, "+21", "model_on_bench.json -> exp(model_mean)", 0)
F = r"checkpoint shifts pair $\pt$ by $+21\%$ to $+24\%$"
t(F, "+24", "model_on_bench.json -> exp(model_mean)", 0); t(F, "+21", "model_on_bench.json -> exp(model_mean)", 0)
t(r"Kolmogorov--Smirnov distance of $0.0357 < 0.04$", "0.0357", "C2_identity_report", 4)
allr = [r["test"]["width_ratio"] for r in unp if r["arch"] == "flow_m"]
F = r"the unpaired flow has a width ratio of $1.033 \pm 0.036$"
add(F, "1.033", np.mean(allr), 3, "IDN-B5 S4"); add(F, "0.036", np.std(allr, ddof=1), 3, "IDN-B5 S4")
add(r"Every unpaired run passes all 20 sample-only checks", "20", 20 if pass5 == n5 else -1, 0, "IDN-B5 S5: every run passes")
for start, arch in (("Event MLP-S &", "mlp_s"), ("Event MLP-M &", "mlp_m"), ("Event MLP-L &", "mlp_l"), ("Per-muon MLP &", "fac_m"), ("Normalizing flow &", "flow_m")):
    line = [l for l in TEX.splitlines() if l.startswith(start)]
    assert len(line) == 1, start
    cell = [c.strip() for c in line[0].rstrip("\\ ").split("&")]
    r = s5[arch]
    add(line[0], cell[1], r["paired_at_truth"]["k"], 0, "IDN-B5 S5"); add(line[0], cell[2], r["unpaired_in_band"]["k"], 0, "IDN-B5 S5"); add(line[0], cell[3], r["unpaired_sample"]["n_pass"], 0, "IDN-B5 S5")
    for c, k in zip(cell[4:8], KEYS):
        m_, s_ = c.strip("$").split(r"\pm")
        add(line[0], m_.strip(), mean(arch, k), 2, "IDN-B5 S4, table I"); add(line[0], s_.strip(), sd(arch, k), 2, "IDN-B5 S4, table I")
perm = {a: [gs[(a, "unpaired")]["rep_perm_importance"][k]["mean_dAUC"] for k in ("mass", "angles_single")] for a in ("mlp_s", "mlp_m", "mlp_l", "fac_m", "flow_m")}
mlps = [v for a, x in perm.items() if a != "flow_m" for v in x]
F = r"($\Delta\mathrm{AUC} = 0.04$--$0.06$ for the MLPs, $0.02$--$0.03$ for the flow)"
add(F, "0.04", min(mlps), 2, "idn_c2st.json rep_perm_importance"); add(F, "0.06", max(mlps), 2, "idn_c2st.json rep_perm_importance"); add(F, "0.02", min(perm["flow_m"]), 2, "idn_c2st.json rep_perm_importance"); add(F, "0.03", max(perm["flow_m"]), 2, "idn_c2st.json rep_perm_importance")
t(r"separates 70/70 of these models ($r = 0.9923$)", "0.9923", "idn_c2st_rev1", 4)
F = r"($z_{\mathrm{AUC}} = +0.45$), yet crosses the single-muon observable bound at $5.21\sigma$"
t(F, "+0.45", "I3_region", 2); t(F, "5.21", "I3_region", 2)
add(r"the 16 single-muon observables find 1/70 of the unpaired failures", "1", sum(bool(m["idn_s1_seen"]) for m in c2st["models"] if m["training"] == "unpaired"), 0, "idn_c2st.json")
F = r"at its prior, $\rho=1.000$."
t(F, "1.000", "P3.z_only_directions", 3); t(r"constrains this direction to $\rho \le 0.41$", "0.41", "rho_ZJ", 2)
sc = [x for x in R("studies/FSH1/S3_fisher.json")["scenarios"] if x["groups"] == 2 and x["sets"] == "ZJ" and x["prior_scale"] == 1.0 and x.get("targets") and x["floor_peak"] == 3e-4 and x["charge_statistic"]]
assert len(sc) == 1
rp = dict(zip(sc[0]["names"], sc[0]["rho_par"]))
by = lambda stem: sorted(v for k, v in rp.items() if k.startswith(stem))
for F, stem, lo, hi in ((r"$\rho = 0.022$--$0.031$ \\", 'a', "0.022", "0.031"), (r"$\rho = 0.025$--$0.059$ \\", 'kappa', "0.025", "0.059"), (r"$\rho = 0.367$--$0.449$ \\", 'eps', "0.367", "0.449")):
    assert len(by(stem)) == 2
    add(F, lo, by(stem)[0], 3, "S3_fisher.json rho_par"); add(F, hi, by(stem)[1], 3, "S3_fisher.json rho_par")
add(r"$Z$ mass by charge & $7.0\times 10^{-5}$ \\", "7.0", float(np.sqrt(C[i0][i0] + C[i1][i1] - 2 * C[i0][i1])) / 1e-5, 1, "S3_fisher.json")
F = r"($+0.05 \pm 0.83\%$ inclusive; $-0.67 \pm 0.84\%$ two-muon)"
t(F, "+0.05", "FND5q Ks-FS", 2); t(F, "0.83", "FND5q Ks-FS", 2); t(F, "-0.67", "FND5q Ksn-FSn", 2); t(F, "0.84", "FND5q Ksn-FSn", 2)
F = r"corresponds to a 7--28~cm lever arm"
t(F, "28", "fd_measure", 0); t(F, "7", "fd_measure", 0)
F = r"describes 92\% of the barrel variation but only 9\% of the endcap"
t(F, "92", "sim_map_decomp", 0); t(F, "9", "sim_map_decomp", 0)
add(r"fits all 9,312 parameters at once", "9,312", 2 * 48 * 96 + 2 * 48, 0, "2 x 48 x 96 + 2 x 48")
add(r"smoothness length $\ell = 0.25$", "0.25", R("probes/2026-12-10_correlation_length/cl_select.json")["choice"]["ell"], 2, "cl_select.json")
add(r"a 9,474-weight neural network", "9,474", R("probes/2026-12-03_network_sandbox/nw_train.json")["n_weights"], 0, "nw_train.json")
V = R("studies/FGV1/S9_verdict.json")
rms = [V[w]["pull_rms"]["all_216"] for w in ("V2", "V1", "V5")]
F = r"stays at $e \le 261.8$ versus the 311.2 limit"
t(F, "261.8", "FGV1/S9_verdict.json -> V1", 1); t(F, "311.2", "V2.a_e.line", 1)
F = r"between 1.001 and 1.011, with 0/648 per-cell outliers"
add(F, "1.001", min(rms), 3, "FGV1 S9"); add(F, "1.011", max(rms), 3, "FGV1 S9"); add(F, "648", 3 * 216, 0, "3 x 216")
t(r"is retrieved at 99.87\% of its input value", "99.87", "common_d_ratio", 2)
F = r"200-replica pull RMS 1.001--1.011 (0/648 outliers); 1.04\% median worst-bin width error; 99.87\% $\bar{d}$ recovery"
cen = R("studies/FGV1/parts/cen_M.json")
trk, cek, sdk = (np.asarray(cen[k][8:16], float) for k in ("truth", "centre", "sd_post"))
wb = [100 * float(np.max(np.abs((1 + cek + np.asarray(cp["pull"][8:16], float) * sdk) / (1 + trk) - 1)))
      for pf in sorted(glob.glob(str(ROOT / "studies/FGV1/parts/v1_b*.json"))) for cp in json.loads(Path(pf).read_text(encoding="utf-8"))["copies"]]
assert len(wb) == 200
add(F, "1.001", min(rms), 3, "FGV1 S9"); add(F, "1.011", max(rms), 3, "FGV1 S9"); add(F, "1.04", np.median(wb), 2, "FGV1 parts v1"); t(F, "99.87", "common_d_ratio", 2)
F = r"had a median of 1.04\% with values ranging between 0.21\% and 2.05\%."
add(F, "1.04", np.median(wb), 2, "FGV1 parts v1"); add(F, "0.21", min(wb), 2, "FGV1 parts v1"); add(F, "2.05", max(wb), 2, "FGV1 parts v1")
t(r"$\Jpsi$ tail is caught in 50/50 test runs", "50", "V4.v4_detect_count", 0)
F = r"triggered the check in 43/50, 45/50, and 45/50 replicas"
t(F, "43", "V6.slope.above_alarm", 0); t(F, "45", "V6.endcap.above_alarm", 0); t(F, "45", "V6.step40.above_alarm", 0)
add(r"none of the 200 null replicas exceeds", "200", 200 if V["V2"]["charge_chi2_X"]["false_alarm_count"] == 0 else -1, 0, "FGV1 S9: no replica above the line")
t(r"second implementation within $3.3\times 10^{-12}$ of the posterior errors", "3.3", "compare_FGREV1_full", 1)
bc = solve["boundary_controls"]
add(r"gives values for $X$ that are still above 390.", "390", min(bc[k]["X_data"] for k in ("P25", "T10", "T14")), 0, "S2_solve.json boundary_controls, smallest")
F = r"Single-row pulls reach $+4.7\sigma$ and $-4.4\sigma$."
t(F, "+4.7", "top_10_charge_rows", 1); t(F, "-4.4", "top_10_charge_rows", 1)
r216 = np.asarray(solve["active_posterior"]["rho_216"], float)
fixed = lambda a, b: int((r216[a:b] <= 1 / np.sqrt(10)).sum())
F = r"160 have $\rho < 0.316$, which are all 8 scale bins, all 8 $K$ bins, all 96 $E$ cells, and 48 of the 96 $O$ cells."
add(F, "160", fixed(0, 216), 0, "S2_solve.json rho_216"); add(F, "8", fixed(0, 8), 0, "S2_solve.json rho_216"); add(F, "8", fixed(8, 16), 0, "S2_solve.json rho_216"); add(F, "96", fixed(24, 120), 0, "S2_solve.json rho_216"); add(F, "48", fixed(120, 216), 0, "S2_solve.json rho_216")
add(r"they fix 160 of the 216 cell averages", "160", fixed(0, 216), 0, "S2_solve.json rho_216"); add(r"Audits 216 cell modes ($\rho < 0.316$ for 160)", "160", fixed(0, 216), 0, "S2_solve.json rho_216")
ap = solve["active_posterior"]
F = r"The common scale shifts by $(+0.9835 \pm 0.0338)\times 10^{-3}$, and $K(\eta)$ increases from 0.0734 in the barrel to 0.1178 in the outer endcap."
K8 = np.asarray(ap["readings_216"][8:16], float)
add(F, "+0.9835", np.mean(ap["readings_216"][:8]) / 1e-3, 4, "S2_solve.json, mean of the eight scales"); add(F, "0.0338", R("probes/2026-12-09_global_track_rule/gt_run.json")["runs"]["main_n2.0"]["sd"][40] / 1e-3, 4, "gt_run.json, same solution"); add(F, "0.0734", K8[2:6].mean(), 4, "S2_solve.json, four inner bins"); add(F, "0.1178", max(K8[0], K8[7]), 4, "S2_solve.json, outermost bins")
F = r"have differences in worst-cell widths of 20.9\% to 64.0\% (medians 34.4\% to 50.1\%) although all 100 pass sample checks."
add(F, "20.9", min(w56), 1, "IDN-B5, B6 S4"); add(F, "64.0", max(w56), 1, "IDN-B5, B6 S4"); add(F, "34.4", min(med), 1, "IDN-B5, B6 S4"); add(F, "50.1", max(med), 1, "IDN-B5, B6 S4"); add(F, "100", pass5 + s6["unpaired_sample"]["n_pass"], 0, "IDN-B5, B6 S5")
F = r"worst-cell width error 20.9\%--64.0\%"
add(F, "20.9", min(w56), 1, "IDN-B5, B6 S4"); add(F, "64.0", max(w56), 1, "IDN-B5, B6 S4")
F = r"$K(\eta)$ increases from 0.068 to 0.093"
t(F, "0.068", "runs.main_n1.5.est", 3); t(F, "0.093", "runs.main_frozen.est", 3)
sff = R("probes/2026-12-04_stretch_function/sf_result.json")["final"]
sl = {k: (v, v * d) for k, v, d in zip(sff["names"], sff["slope"], sff["sd_ln_slope"]) if k.startswith("g0")}
core = [v for k, v in sl.items() if k.endswith("z0-1")]
shoulder = [v[0] for k, v in sl.items() if k.endswith("z1-2")]
F = r"sharper cores for CMS peaks ($1.060 \pm 0.012$) and wider shoulders ($1.085$--$1.215$)"
add(F, "1.060", core[0][0], 3, "sf_result.json final.slope"); add(F, "0.012", core[0][1], 3, "sf_result.json final.slope"); add(F, "1.085", min(shoulder), 3, "sf_result.json final.slope"); add(F, "1.215", max(shoulder), 3, "sf_result.json final.slope")
F = r"excess of $1{,}254 \pm 304$ pairs"
t(F, "1{,}254", "gi_z_wing", 0); t(F, "304", "gi_z_wing", 0)
tg = [x["targets"] for x in R("studies/FSH1/S3_fisher.json")["scenarios"] if x["groups"] == 2 and x["sets"] == "ZJ" and x["prior_scale"] == 1.0 and x.get("targets")][0]
at1 = {x["group"]: x for x in tg if x["pt"] == 1000.0}
F = r"a 1~TeV muon has a $4$--$6\times 10^{-5}$ uncertainty in its momentum scale. The forecast precision in its curvature ($4.9$--$6.5\times 10^{-3}$)"
add(F, "4", at1[0]["scale"] / 1e-5, 0, "S3_fisher.json targets"); add(F, "6", at1[1]["scale"] / 1e-5, 0, "S3_fisher.json targets"); add(F, "4.9", at1[0]["curvature"] / 1e-3, 1, "S3_fisher.json targets"); add(F, "6.5", at1[1]["curvature"] / 1e-3, 1, "S3_fisher.json targets")
t(r"the two datasets agree to 0.3\%.", "0.3", "2026-12-08_charge_asymmetry_counts", 1)
F = r"to distinguish 69/70 unpaired models"
add(F, "69", seen, 0, "idn_c2st.json"); add(r"0/60 paired controls were misclassified", "0/60", falsep, 0, "idn_c2st.json")
add(r"only the 209 charge rows were kept blind until the analysis was frozen.", "209", solve["solves"]["main_with_charge_C"]["charge"]["charge_rows"], 0, "S2_solve.json charge_rows")
add(r"Zero of 32 held-out", "32", len(verdict["tests"]), 0, "S9_verdict.json")
F = r"width ratios $1.006 \pm 0.025$ and $0.999 \pm 0.020$"
pc, yc = test("psi2S", "combined, judged cells", "s"), test("Ups", "combined, judged cells", "s")
G = r"width ratios for $\psitwo$ is $1.006 \pm 0.025$, while for $\Ups$ it is $0.999 \pm 0.020$."
for F in (F, G):
    add(F, "1.006", pc["value"], 3, "S9_verdict.json"); add(F, "0.025", pc["total"], 3, "S9_verdict.json"); add(F, "0.999", yc["value"], 3, "S9_verdict.json"); add(F, "0.020", yc["total"], 3, "S9_verdict.json")

num = lambda s: float("".join(c for c in s.split("/")[0].replace("{,}", "").split("\\")[0] if c in "0123456789.+-") or "nan")
out, bad, uncaught = [], 0, 0
for frag, printed, value, dec, src in E:
    ok = TEX.count(frag) == 1 and printed in frag and abs(abs(value) - abs(num(printed.replace("$", "")))) <= 0.5 * 10 ** -dec * (1 + 1e-9)
    shifted = value + np.copysign(10.0 ** -dec, value)
    caught = abs(abs(shifted) - abs(num(printed.replace("$", "")))) > 0.5 * 10 ** -dec * (1 + 1e-9)
    bad += not ok; uncaught += not caught
    out.append({"printed": printed, "source_value": value, "decimals": dec, "source": src, "ok": bool(ok), "shifted_value_is_caught": bool(caught), "fragment": frag[:140]})
    if not ok:
        print("NOT OK", printed, value, dec, src, "| in tex:", TEX.count(frag), "|", frag[:90])
res = {"label": "numbers of the preread sentences edited on 2026-12-15, against their sources", "entries": len(E), "not_ok": bad,
       "shifted_values_not_caught": uncaught, "draws_of_psi2S_cell_17_within_0.01_of_the_limit_1.6": [int(at_limit), len(d17)], "rows": out}
(Path(__file__).parent / "check_preread_numbers.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("entries", len(E), "not ok", bad, "shifted values not caught", uncaught, "| cell 17 draws within 0.01 of 1.6:", at_limit, "of", len(d17))
