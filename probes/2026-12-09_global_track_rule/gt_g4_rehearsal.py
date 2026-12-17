# -*- coding: utf-8 -*-
"""A dress rehearsal of G4 on the readings that were already seen: what the comparison of the held-out resonances looks
like when the error of each test is assembled as the candidate text of sections 7 to 9 proposes.  PROBE; CPU; reads
stored json only.

NOT A JUDGMENT.  G4's protocol is not frozen (statistic, same-sign template, list of cells, combined values and the
rows of the error are proposals waiting for Ziqing), the held-out readings were seen before any of it was written,
and every input is a probe with one check.  The purpose is to show what each open choice does to the picture.

Per test (delta and s of every cell of psi(2S) and of the Upsilon, and the combined values of the judged cells):
  value, statistical error                 interp/gi_fit_results_p1.json (model N)
  posterior of the fields                  gt_post_fit.json: s.d. over 12 draws of N(x_hat, H^-1), templates and fits redone
  rows (absolute shift of the reading when one input is changed; a row is the largest shift among its alternatives)
     same-sign factor of the Z group rows  gt_var_fit.json: kss1p5, kss2p0
     |dxy| < 0.05 cm on the Z data         gt_var_fit.json: dxy
     Z pass weight on / off                gt_var_fit.json: noweight (an upper bound of that row)
     J/psi pass map                        gt_jmap_fit.json: jtable, jwide, jshare (gt_run_jmaps.py); if that file is
                                           missing: jnopass of the same file or, failing that, 0.36 from section 12,
                                           flagged as an upper bound
     Upsilon delta only: total radiation changed by 20 %: 0.145; error of the pole correction: 0.107 (probes of
       2026-12-08).  Both are common to the cells and are applied to every Upsilon cell and to the combined value.
  NOT in the error, listed beside it: the window of the group rows (main_n1p5, main_n2p5) and the solve without the
     rule ("record"): the candidate text treats the window as a reading of "the model is not enough", not as a row.
  expectation: delta = 0 and s = 1; for the Upsilon's delta +0.165 (generator's pole masses against the PDG's, net of
     the J/psi's share; a correction, not an error).  psi(2S): no pole correction was computed.
  total error = sqrt(stat^2 + posterior^2 + sum of rows^2); pull = (value - expectation) / total.
  line: 3.906 (32 tests jointly at 99.7 %: 14 judged cells x 2 quantities + 2 resonances x 2 combined values).
Cells judged: the rule of section 11 of the NOTE (gt_asimov_errors.json); the others are shown and marked.

Predictions (written 2026-12-09 before the posterior, the variants' fits and the pass maps' fits existed; I knew the
statistical pulls: Upsilon combined delta 3.84 before any correction, cell 18's s at 6.0 with the rule on both signs)
  PH1 (0.6) with all same-sign pairs, all 32 tests have |pull| below 3.906 once the error is assembled.
  PH2 (0.6) the Upsilon's combined delta ends between 2.0 and 3.2 total errors (all same-sign pairs).
  PH3 (0.7) with the rule on both signs, the s of Upsilon cell 18 stays above the line.
  PH4 (0.5) the posterior term is smaller than the statistical error in every judged cell, for delta and for s.
  PH5 (0.6) for the Upsilon's combined delta the largest single term after the statistical error is the J/psi pass map.

Added 2026-12-09 03:05, AFTER the predictions above were written and BEFORE the posterior, the variants' fits or the
pass maps' fits existed (the wiring test had run with those three inputs missing):
  one more row, "background factor of the spectrum fit: quadratic instead of linear", from the probe of 2026-12-08
  (`probes/2026-12-08_upsilon_offset/uo_fit_results.json`, variant U3b against its baseline; Upsilon only, measured with
  the fields of 2026-12-04 and without the rule; per cell and combined: delta +0.366, s +0.0243).  It is an upper
  bound in the sense of the old table's "background shape" rows: the data do not ask for the quadratic (sum of the
  cells' chi2 816.1 against 822.8 for 8 more parameters; only cell 18 gains, 155.6 -> 120.3).  psi(2S): not measured.
  I knew its size when adding it, and it changes what PH2 and PH5 would give.  So two assemblies are written:
     A  as specified when the predictions were written (without this row); PH1 to PH5 are judged on A;
     B  with this row; the figure shows B.
Added 2026-12-09 03:40, again before any of the three inputs existed:
  B also takes the row "Z truth: generator difference left after the width convention" (section 9 of the candidate
  text): the shift of the reading for the key ztruth10 of gt_jmap_fit.json (Z model's mass +10 MeV, gt_run_ztruth.py)
  times 0.66 (the measured 6.6 MeV).  My arithmetic expects about 0.05e-4 on the Upsilon's delta.
  C  B plus the mismatch between the training statistic and the spectrum fit, taken as the J/psi's own readings in the
     same fit (delta 0.187e-4, s 0.0080); item 9 of the questions for Ziqing; listed, not shown.
Changed 2026-12-09 04:09, AFTER gt_post_fit.json and gt_var_fit.json had been read and BEFORE gt_jmap_fit.json existed:
  the background row of assembly B is now taken from probes/2026-12-09_spectrum_fit_background_shape/
  quadratic_background.json (the present templates and data; psi(2S) included; per cell |quadratic - straight line|,
  combined values over the judged cells with each fit's own errors) instead of the Upsilon-only reading of 2026-12-08.
  I knew both sets of numbers when making the change (Upsilon combined delta 0.322 against 0.366, s 0.0187 against
  0.0243; psi(2S) 0.288 and 0.0213, new).  Assembly A is untouched and PH1 to PH5 are judged on A, so this changes no
  judgment of a prediction; B and C are descriptions.

usage: python -B gt_g4_rehearsal.py      -> gt_g4_rehearsal.json, figures/2026-12-09_global_track_rule/g4_dress_rehearsal.png
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "..", "figures", "2026-12-09_global_track_rule")
LINE = 3.906
POLE, POLE_ERR, FSR = 0.165, 0.107, 0.145
CONF = [("psi2S|rule, SS all", "psi2S", "psi(2S)", "six"),
        ("Ups|glob, SS all|weighted, reference N", "Ups", "Upsilon, all same-sign pairs", "all"),
        ("Ups|glob|weighted, reference N", "Ups", "Upsilon, rule on both signs", "all")]
QUANT = (("delta1e4", "err_delta1e4", 0.0), ("s", "err_s", 1.0))


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def shifts(F, conf, q, cell, keys, cset=None):
    """Absolute shifts of one reading for the given keys of a 'var'-type fit file; None when a key is missing."""
    if F is None:
        return None
    order = F["other_keys_in_the_order_of_the_lists"]
    C = F["configurations"][conf]
    if cell is None:
        b, cen = C["combined"][cset], C["combined"][cset]["central_" + q]["mean"]
        vals = b["draws_" + q]
    else:
        b = C["cells"][str(cell)]
        cen, vals = b["central"][q], b["draws_" + q]
    out = {}
    for k in keys:
        if k not in order:
            return None
        out[k] = float(vals[order.index(k)] - cen)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    UO = json.load(open(os.path.join(HERE, "..", "2026-12-08_upsilon_offset", "uo_fit_results.json"), encoding="utf-8"))
    uq, ub = UO["U3"]["U3b k quadratic"], UO["baseline"]
    fit = load(os.path.join("interp", "gi_fit_results_p1.json"))["configurations"]
    asim = load("gt_asimov_errors.json")["configurations"]
    post, var, jm = load("gt_post_fit.json"), load("gt_var_fit.json"), load("gt_jmap_fit.json")
    QB = load(os.path.join("..", "2026-12-09_spectrum_fit_background_shape", "quadratic_background.json"))
    QB = None if QB is None else QB["configurations"]
    out = {"label": "probe; dress rehearsal of G4 on readings already seen; NOT a judgment; no line here is in force",
           "line": LINE, "inputs_present": {"posterior": post is not None, "variants": var is not None, "pass_maps": jm is not None},
           "pole_correction_Ups_delta1e4": [POLE, POLE_ERR], "fsr_row_Ups_delta1e4": FSR, "configurations": {}}
    for conf, reg, title, cset in CONF:
        V = fit[conf]["variants"]["N"]
        judged = [int(c) for c in asim[conf]["judged"]]
        tests = []
        for cell in [int(c) for c in V["cells"]] + [None]:
            for q, eq, expect in QUANT:
                if cell is None:
                    cl = judged
                    w = np.array([1.0 / V["cells"][str(c)][eq] ** 2 for c in cl])
                    x = np.array([V["cells"][str(c)][q] for c in cl])
                    val, stat = float((w * x).sum() / w.sum()), float(1.0 / np.sqrt(w.sum()))
                else:
                    val, stat = V["cells"][str(cell)][q], V["cells"][str(cell)][eq]
                t = {"cell": "combined" if cell is None else cell, "quantity": "delta" if q == "delta1e4" else "s", "value": val, "stat": stat,
                     "judged": bool(cell is None or cell in judged), "rows": {}, "beside": {}}
                if post is not None:
                    P = post["configurations"][conf]
                    t["posterior"] = P["combined"][cset]["sd_" + q] if cell is None else P["cells"][str(cell)]["sd_" + q]
                else:
                    t["posterior"] = None
                for row, keys in (("same-sign factor of the Z group rows", ["kss1p5", "kss2p0"]), ("|dxy| < 0.05 cm", ["dxy"]), ("Z pass weight off (bound)", ["noweight"])):
                    s = shifts(var, conf, q, cell, keys, cset)
                    t["rows"][row] = None if s is None else float(max(abs(v) for v in s.values()))
                s = shifts(jm, conf, q, cell, ["jtable", "jwide", "jshare"], cset)
                if s is not None:
                    t["rows"]["J/psi pass map (three alternatives)"] = float(max(abs(v) for v in s.values()))
                    t["jmap_shifts"] = s
                else:
                    s = shifts(jm, conf, q, cell, ["jnopass"], cset)
                    if s is not None:
                        t["rows"]["J/psi pass map (on / off, bound)"] = abs(s["jnopass"])
                    elif cell is None and q == "delta1e4" and reg == "Ups":
                        t["rows"]["J/psi pass map (on / off, bound; section 12)"] = 0.36
                for k in ("main_n1p5", "main_n2p5", "record"):
                    s = shifts(var, conf, q, cell, [k], cset)
                    t["beside"][k] = None if s is None else s[k]
                if reg == "Ups" and q == "delta1e4":
                    expect = POLE
                    t["rows"]["total radiation changed by 20 %"] = FSR
                    t["rows"]["error of the pole correction"] = POLE_ERR
                parts = [stat] + ([t["posterior"]] if t["posterior"] is not None else []) + [v for v in t["rows"].values() if v is not None]
                t["expectation"], t["total_A"] = expect, float(np.sqrt(np.sum(np.square(parts))))
                late = None
                if QB is not None and conf in QB:
                    lc, qc = QB[conf]["line_cells"], QB[conf]["quad_cells"]
                    if cell is None:
                        cm = []
                        for cells_ in (lc, qc):
                            ww = np.array([1.0 / cells_[str(c)][eq] ** 2 for c in judged])
                            cm.append(float((ww * np.array([cells_[str(c)][q] for c in judged])).sum() / ww.sum()))
                        late = abs(cm[1] - cm[0])
                    elif str(cell) in qc and not qc[str(cell)]["at_bound"]:
                        late = abs(qc[str(cell)][q] - lc[str(cell)][q])
                    t["background_row_source"] = "quadratic_background.json (2026-12-09)"
                elif reg == "Ups":
                    late = abs(uq["change_in_" + ("delta" if q == "delta1e4" else "s")]) if cell is None else abs(uq["cells"][str(cell)][q] - ub["cells"][str(cell)][q])
                    t["background_row_source"] = "uo_fit_results.json U3b (2026-12-08)"
                t["row_added_late_background_quadratic"] = late
                zt = shifts(jm, conf, q, cell, ["ztruth10"], cset)
                t["row_added_late_Z_truth_6p6_MeV"] = None if zt is None else abs(0.66 * zt["ztruth10"])
                t["total"] = float(np.sqrt(t["total_A"] ** 2 + (late or 0.0) ** 2 + (t["row_added_late_Z_truth_6p6_MeV"] or 0.0) ** 2))
                t["total_C"] = float(np.sqrt(t["total"] ** 2 + (0.187 if q == "delta1e4" else 0.0080) ** 2))
                t["pull_stat_only"], t["pull_A"], t["pull"] = (val - expect) / stat, (val - expect) / t["total_A"], (val - expect) / t["total"]
                t["pull_C"] = (val - expect) / t["total_C"]
                tests.append(t)
        out["configurations"][conf] = {"title": title, "region": reg, "judged_cells": judged, "tests": tests}
    # the 32 tests of the proposed list: psi(2S) + Upsilon with one of the two same-sign templates
    T = {}
    for tag, ups in (("all same-sign pairs", CONF[1][0]), ("rule on both signs", CONF[2][0])):
        L = [t for c in (CONF[0][0], ups) for t in out["configurations"][c]["tests"] if t["judged"]]
        worst = max(L, key=lambda t: abs(t["pull"]))
        worst_a = max(L, key=lambda t: abs(t["pull_A"]))
        T[tag] = {"tests": len(L), "above_the_line": [[t["cell"], t["quantity"], round(t["pull"], 2)] for t in L if abs(t["pull"]) >= LINE],
                  "largest": [worst["cell"], worst["quantity"], worst["pull"]],
                  "assembly_A_above_the_line": [[t["cell"], t["quantity"], round(t["pull_A"], 2)] for t in L if abs(t["pull_A"]) >= LINE],
                  "assembly_A_largest": [worst_a["cell"], worst_a["quantity"], worst_a["pull_A"]],
                  "largest_stat_only": max(abs(t["pull_stat_only"]) for t in L),
                  "assembly_C_largest": max(abs(t["pull_C"]) for t in L),
                  "combined_pulls_stat_A_B_C": {"%s %s" % (c.split("|")[0], t["quantity"]): [round(t["pull_stat_only"], 2), round(t["pull_A"], 2), round(t["pull"], 2), round(t["pull_C"], 2)]
                                                for c in (CONF[0][0], ups) for t in out["configurations"][c]["tests"] if t["cell"] == "combined"}}
    U = [t for t in out["configurations"][CONF[1][0]]["tests"] if t["cell"] == "combined" and t["quantity"] == "delta"][0]
    c18 = [t for t in out["configurations"][CONF[2][0]]["tests"] if t["cell"] == 18 and t["quantity"] == "s"][0]
    complete = post is not None and var is not None
    pred = {"complete_inputs": bool(complete and jm is not None)}
    pred["judged_on"] = "assembly A (as specified when the predictions were written)"
    pred["PH1"] = {"above_the_line_with_all_same_sign_pairs": T["all same-sign pairs"]["assembly_A_above_the_line"], "hit": len(T["all same-sign pairs"]["assembly_A_above_the_line"]) == 0,
                   "assembly_B": T["all same-sign pairs"]["above_the_line"]}
    pred["PH2"] = {"pull_of_the_Upsilon_combined_delta": U["pull_A"], "hit": bool(2.0 <= U["pull_A"] <= 3.2), "assembly_B": U["pull"]}
    pred["PH3"] = {"pull_of_cell_18_s_rule_on_both_signs": c18["pull_A"], "hit": bool(abs(c18["pull_A"]) >= LINE), "assembly_B": c18["pull"]}
    if post is not None:
        worse = [[c, t["cell"], t["quantity"], t["posterior"] / t["stat"]] for c, _, _, _ in CONF for t in out["configurations"][c]["tests"]
                 if t["judged"] and t["cell"] != "combined" and t["posterior"] >= t["stat"]]
        pred["PH4"] = {"judged_cells_where_the_posterior_exceeds_the_statistical_error": worse, "hit": len(worse) == 0}
    terms = dict(U["rows"])
    if U["posterior"] is not None:
        terms["posterior of the fields"] = U["posterior"]
    terms = {k: v for k, v in terms.items() if v is not None}
    big = max(terms, key=terms.get)
    pred["PH5"] = {"terms_of_the_Upsilon_combined_delta": terms, "largest": big, "hit": big.startswith("J/psi pass map"),
                   "row_added_late": U["row_added_late_background_quadratic"]}
    out["summary"], out["predictions"] = T, pred
    out["levers_Upsilon_combined"] = levers(out, post, var, jm, UO)
    json.dump(out, open(os.path.join(HERE, "gt_g4_rehearsal.json"), "w", encoding="utf-8"), indent=1, default=float)
    for conf, _, title, _ in CONF:
        print(title)
        for t in out["configurations"][conf]["tests"]:
            print("   %-8s %-5s %s value %+8.4f  expect %+.3f  stat %.4f  post %s  rows %s  late row %s  total %.4f  pull %+5.2f (A %+5.2f, stat only %+5.2f)   beside: %s"
                  % (t["cell"], t["quantity"], "judged  " if t["judged"] else "reported", t["value"], t["expectation"], t["stat"],
                     "%.4f" % t["posterior"] if t["posterior"] is not None else "  -   ",
                     " ".join("%.3g" % v if v is not None else "-" for v in t["rows"].values()),
                     "%.3g" % t["row_added_late_background_quadratic"] if t["row_added_late_background_quadratic"] is not None else "-",
                     t["total"], t["pull"], t["pull_A"], t["pull_stat_only"],
                     " ".join("%s %+.3g" % (k[-4:], v) for k, v in t["beside"].items() if v is not None)))
    print("summary: " + json.dumps(T, default=float))
    print("predictions: " + json.dumps(pred, default=float))
    print("levers on the Upsilon's combined values (all same-sign pairs): shift of delta [1e-4], shift of s")
    for g, name, dd, ds in out["levers_Upsilon_combined"]["rows"]:
        print("   %-34s %-62s %s  %s" % (g, name, "%+7.3f" % dd if dd is not None else "   -   ", "%+8.4f" % ds if ds is not None else "    -   "))
    plot(out)
    plot_levers(out)


def levers(out, post, var, jm, UO):
    """Everything measured so far that moves the Upsilon's combined delta and s (configuration: rule on OS, all SS)."""
    conf, cset = CONF[1][0], CONF[1][3]
    U = {t["quantity"]: t for t in out["configurations"][conf]["tests"] if t["cell"] == "combined"}
    rows = []

    def add(group, name, F, key, scale=1.0):
        d, s = shifts(F, conf, "delta1e4", None, [key], cset), shifts(F, conf, "s", None, [key], cset)
        if d is not None:
            rows.append([group, name, scale * d[key], scale * s[key]])

    for key, name in (("main_n1p5", "window of the group rows 1.5 sigma68 (main: 2)"), ("main_n2p5", "window of the group rows 2.5 sigma68"),
                      ("main_frozen", "frozen window of the group rows"), ("kss1p5", "same-sign factor of the Z group rows 1.5 (main: 1.75)"),
                      ("kss2p0", "same-sign factor of the Z group rows 2.0"), ("dxy", "|dxy| < 0.05 cm on the Z data"),
                      ("noweight", "Z model without its pass weight"), ("record", "Z data and model without the rule")):
        add("fields: variants of the solve", name, var, key)
    for key, name in (("jnopass", "J/psi model without its pass weight (bound)"), ("jtable", "J/psi pass map: binned table"),
                      ("jwide", "J/psi pass map: trained in the wide window"), ("jshare", "J/psi pass map: times a constant per charge ordering")):
        add("fields: J/psi pass map", name, jm, key)
    add("fields: Z truth", "Z truth mass +6.6 MeV (generator difference left after the width convention)", jm, "ztruth10", 0.66)
    # the background factor on the present templates and data (2026-12-09), signed, same combination as the row in main()
    QB = load(os.path.join("..", "2026-12-09_spectrum_fit_background_shape", "quadratic_background.json"))
    if QB is not None and conf in QB["configurations"]:
        judged = out["configurations"][conf]["judged_cells"]
        lc, qc = QB["configurations"][conf]["line_cells"], QB["configurations"][conf]["quad_cells"]
        sh = []
        for q, eq in (("delta1e4", "err_delta1e4"), ("s", "err_s")):
            cm = []
            for cells_ in (lc, qc):
                ww = np.array([1.0 / cells_[str(c)][eq] ** 2 for c in judged])
                cm.append(float((ww * np.array([cells_[str(c)][q] for c in judged])).sum() / ww.sum()))
            sh.append(cm[1] - cm[0])
        rows.append(["spectrum fit (present templates, 12-09)", "background factor quadratic instead of linear (bound; all eight cells)", sh[0], sh[1]])
        bar = [c for c in judged if c in (2, 3, 7, 8)]
        sh = []
        for q, eq in (("delta1e4", "err_delta1e4"), ("s", "err_s")):
            cm = []
            for cells_ in (lc, qc):
                ww = np.array([1.0 / cells_[str(c)][eq] ** 2 for c in bar])
                cm.append(float((ww * np.array([cells_[str(c)][q] for c in bar])).sum() / ww.sum()))
            sh.append(cm[1] - cm[0])
        rows.append(["spectrum fit (present templates, 12-09)", "the same, only the four cells with mean |eta| < 1.2", sh[0], sh[1]])
    ub, U3 = UO["baseline"], UO["U3"]
    for key, name in (("U3b k quadratic", "background factor quadratic instead of linear (bound)"), ("U3a only 1S, range", "fit of the 1S line alone"),
                      ("U3c delta per line", "one delta per Upsilon line"), ("U3e bin width doubled", "bins twice as wide"), ("U3d s fixed to 1", "s fixed to 1")):
        rows.append(["spectrum fit (probe of 12-08, 12-04 fields, no rule)", name, U3[key]["change_in_delta"], U3[key]["change_in_s"]])
    rows.append(["truth of the Upsilon (probe of 12-08)", "total radiation changed by 20 % (net of the J/psi's response)", -FSR, None])
    rows.append(["truth of the Upsilon (probe of 12-08)", "re-weighted to the data's |y| and pT", -0.040, None])
    rows.append(["truth of the Upsilon (probe of 12-08)", "pole masses, PDG minus generator (a correction, +- 0.107)", POLE, None])
    return {"configuration": conf, "delta1e4": [U["delta"]["value"], U["delta"]["stat"]], "s": [U["s"]["value"], U["s"]["stat"]],
            "posterior_sd": [U["delta"]["posterior"], U["s"]["posterior"]], "rows": rows}


def plot_levers(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = out["levers_Upsilon_combined"]
    rows = L["rows"]
    groups = []
    for r in rows:
        if r[0] not in groups:
            groups.append(r[0])
    palette = {"fields: variants of the solve": "#0072B2", "fields: J/psi pass map": "#D55E00", "fields: Z truth": "#009E73",
               "spectrum fit (present templates, 12-09)": "#444444", "spectrum fit (probe of 12-08, 12-04 fields, no rule)": "#a0a0a0",
               "truth of the Upsilon (probe of 12-08)": "#CC79A7"}
    colors = {g: palette.get(g, "#56B4E9") for g in groups}
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 0.36 * len(rows) + 2.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(rows))[::-1]
    for ax, col, stat, post, lab, fmt in ((axes[0], 2, L["delta1e4"][1], L["posterior_sd"][0], "shift of the Upsilon's combined delta [1e-4]", "%+.2f"),
                                          (axes[1], 3, L["s"][1], L["posterior_sd"][1], "shift of the Upsilon's combined s", "%+.4f")):
        ax.axvspan(-stat, stat, color="#e9e9e9", zorder=0, label="statistical error of the reading (+- %s)" % (fmt % stat).lstrip("+"))
        if post is not None:
            ax.axvspan(-post, post, color="#c9c9c9", zorder=0, label="posterior of the fields (+- %s)" % (fmt % post).lstrip("+"))
        vals = [r[col] for r in rows]
        for yy, r, v in zip(y, rows, vals):
            if v is None:
                continue
            ax.barh([yy], [v], height=0.62, color=colors[r[0]], zorder=2)
            ax.annotate(fmt % v, (v, yy), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_xlabel(lab)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        m = max([abs(v) for v in vals if v is not None] + [stat]) * 1.25
        ax.set_xlim(-m, m)
        ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[1] for r in rows], fontsize=8.5)
    import matplotlib.patches as mpatches
    fig.legend(handles=[mpatches.Patch(color=colors[g], label=g) for g in groups], loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("What moves the Upsilon's combined peak shift (measured: %+.2f +- %.2f) and width ratio (%.4f +- %.4f); rule on OS, all same-sign pairs.  "
                 "Probe numbers, one check; levers are not corrections." % (L["delta1e4"][0], L["delta1e4"][1], L["s"][0], L["s"][1]), fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(FIG, "upsilon_levers.png"), dpi=140)
    print("levers figure written")


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, red, green, grey = "#0072B2", "#D55E00", "#009E73", "#8a8a8a"
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharey="row")
    for j, (conf, reg, title, _) in enumerate(CONF):
        B = out["configurations"][conf]
        for i, quant in enumerate(("delta", "s")):
            ax = axes[i, j]
            L = [t for t in B["tests"] if t["quantity"] == quant]
            for x, t in enumerate(L):
                col = (blue if t["cell"] != "combined" else red) if t["judged"] else grey
                ax.errorbar([x], [t["value"]], yerr=[t["total"]], fmt="none", ecolor=col, elinewidth=1.2, capsize=4, alpha=0.55)
                ax.errorbar([x], [t["value"]], yerr=[t["stat"]], fmt="o", color=col, ms=5, elinewidth=2.4, capsize=0,
                            mfc=col if t["judged"] else "white")
                ax.annotate("%+.1f" % t["pull"], (x, t["value"] + t["total"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, color=col)
            ex = L[0]["expectation"]
            ax.axhline(ex, color="black", lw=0.9)
            if quant == "delta" and reg == "Ups":
                ax.axhline(0.0, color="black", lw=0.6, ls=":")
            ax.set_xticks(range(len(L)))
            ax.set_xticklabels([str(t["cell"]) if t["cell"] != "combined" else "judged\ncells" for t in L], fontsize=9)
            lim = (-14, 14) if quant == "delta" else (0.9, 1.2)
            ax.set_ylim(*lim)
            for x, t in enumerate(L):
                if not (lim[0] < t["value"] < lim[1]):
                    ax.annotate("%.3g" % t["value"], (x, lim[1] if t["value"] >= lim[1] else lim[0]), xytext=(0, -12 if t["value"] >= lim[1] else 6),
                                textcoords="offset points", ha="center", fontsize=8, color=grey if not t["judged"] else blue)
            ax.grid(axis="y", color="#dddddd", lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(title, fontsize=11)
            if i == 1:
                ax.set_xlabel("cell")
            if j == 0:
                ax.set_ylabel("peak shift still asked for, delta [1e-4]" if quant == "delta" else "width stretch still asked for, s")
    axes[0, 0].plot([], [], "o", color=blue, label="cell that would be judged (thick bar: statistical; thin: assembled error)")
    axes[0, 0].plot([], [], "o", color=grey, mfc="white", label="cell reported only (expected error above one third of the prior)")
    axes[0, 0].plot([], [], "o", color=red, label="judged cells combined")
    axes[0, 0].plot([], [], "-", color="black", lw=0.9, label="expectation (Upsilon delta: +0.165 from the pole masses)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    miss = [k for k, v in out["inputs_present"].items() if not v]
    fig.suptitle("Dress rehearsal of G4 on readings already seen: NOT a judgment (protocol not frozen; probe numbers, one check). "
                 "Numbers above the bars: (value - expectation) / assembled error; the proposed line is %.3f.\n"
                 "Assembled error here = statistical + posterior of the fields + rows, INCLUDING the background-shape row and the Z-truth row "
                 "added after the predictions were written (assembly B; assembly A, without them, is in the json)." % out["line"]
                 + ("  MISSING INPUTS: " + ", ".join(miss) if miss else ""), fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "g4_dress_rehearsal.png"), dpi=140)
    print("figure written")


if __name__ == "__main__":
    main()
