# -*- coding: utf-8 -*-
"""The held-out comparison (G4) on the readings already seen, with the error assembled as decided on 2026-12-10.
PROBE; CPU; reads stored json only.  NOT A JUDGMENT: sections 7 to 9 are not frozen, the readings were seen before the
choices were made, every input is a probe with one check.

Decisions of 2026-12-10 used here (items of the candidate text):
  1  the statistic is the spectrum fit's delta and s
  2  same-sign template: all same-sign pairs times a free straight line; with the rule on both signs, cell 18 is
     reported beside
  3  judged cells: expected errors of delta and of s both at most a third of the prior width (gt_asimov_errors.json)
  4  the combined values of the judged cells are judged too: 14 x 2 + 2 x 2 = 32 tests, line 3.906
  8  the background shape of the spectrum fit (quadratic instead of a straight line) enters the error, cell by cell;
     the Upsilon's four barrel cells combined are shown beside the combination of all its cells
  9  the mismatch "training statistic against spectrum fit" does NOT enter; the J/psi's and the Z's own readings in
     the same fit are listed beside as the closure of the training resonances
  10 the row "J/psi pass map" is the largest shift among the three alternative maps
Total error of a test = stat (+) posterior of the fields (+) rows (absolute shift of the reading).  Two assemblies:
  B    the rows of assembly B of the rehearsal of 2026-12-09 (gt_g4_rehearsal.py): same-sign factor of the Z group
       rows (1.5, 2.0); |dxy| < 0.05 cm; Z pass weight off (bound); J/psi pass map (largest of three alternatives);
       background shape of the spectrum fit; Z truth, what is left after the width convention (0.66 x the shift for
       +10 MeV); Upsilon's delta only: total radiation changed by 20 % (0.145) and the error of the pole correction
       (0.107).  With the decisions above this IS the decided assembly as far as the rehearsal went.
  ALL  B plus the rows of section 9 of the candidate text that carry a number for these readings and were left out of
       the rehearsal: the resonance's own pass numbers off (bound; Upsilon: the 16 numbers, variant Nnp; psi(2S): its
       table, variant N_nopass - section 9 had no row for the psi(2S), it is added); Upsilon pT weight off (bound);
       Z truth, our own generator's switches (bound 9.2 MeV: 0.92 x the shift for +10 MeV).
       The frozen rule (2026-11-28) is "all rows of section 9", so ALL is the one the text describes.  It was put
       together AFTER the readings and the sizes of these rows were known; every added row can only lower a pull.
Not in either (section 9): the window of the group rows (a reading of "the model is not enough", listed beside), the
other ways of doing the spectrum fit (other estimators, listed in section 9), the direction term (no number for these
readings), the rows still marked empty.
Expectation: delta = 0, s = 1; Upsilon's delta +0.165 (pole masses; a correction).
Combinations.  The judged ones (psi(2S) "six", Upsilon "all") take the stored combinations of gt_post_fit.py (each
draw or variant combined with its own fit errors), as the rehearsal did.  Other cell sets (the Upsilon's four barrel
cells, its four other cells) are not stored: weights 1 / stat^2 of the central fit, the same weights for every draw
and variant.

Known answers (written before running)
  KG1  the 32 tests reproduce assembly B of gt_g4_rehearsal.json: value, statistical error, posterior term and pull,
       each within 1e-9 (absolute for the pull, relative for the others).
  KG2  on the three stored combinations, the posterior term computed with the central fit's weights (the way used for
       the sets that are not stored) is within 10 percent of the stored one, for both quantities.
Predictions (written 2026-12-10 before running; I know assembly B of the rehearsal: largest pull 1.98, and the sizes
of the added rows from section 9: Upsilon combined delta 0.009 and 0.011, s 0.0003 and 0.0041)
  PD1 (0.85)  no test of the 32 is above the line in B or in ALL; in both the largest is the Upsilon's combined
              delta, between 1.8 and 2.0.
  PD2 (0.6)   the Upsilon's four barrel cells combined (ALL): delta between 2.0 and 3.0 total errors above its
              expectation, s within 1 total error of 1.
  PD3 (0.7)   going from B to ALL changes no pull of the 32 by more than 0.15, except the Upsilon's s (cells and
              combined), where the pT-weight row is comparable to the statistical error.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
LINE, POLE, POLE_ERR, FSR = 3.906, 0.165, 0.107, 0.145
PSI, UPS, UPS_RULE = "psi2S|rule, SS all", "Ups|glob, SS all|weighted, reference N", "Ups|glob|weighted, reference N"
NOWEIGHT = {UPS: "Ups|glob, SS all|no weight", UPS_RULE: "Ups|glob|no weight"}
QUANT = (("delta1e4", "err_delta1e4"), ("s", "err_s"))
BARREL, OTHER = [2, 3, 7, 8], [12, 13, 17, 18]
B_ROWS = ("same-sign factor of the Z group rows", "|dxy| < 0.05 cm", "Z pass weight off (bound)", "J/psi pass map (largest of three alternatives)",
          "background shape of the spectrum fit", "Z truth: left after the width convention (6.6 MeV)", "total radiation changed by 20 %", "error of the pole correction")
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))

fit = load(GT, "interp", "gi_fit_results_p1.json")["configurations"]
asim = load(GT, "gt_asimov_errors.json")["configurations"]
post, var, jm = load(GT, "gt_post_fit.json"), load(GT, "gt_var_fit.json"), load(GT, "gt_jmap_fit.json")
QB = load(PROBES, "2026-12-09_spectrum_fit_background_shape", "quadratic_background.json")["configurations"]
REH = load(GT, "gt_g4_rehearsal.json")


def wmean(vals, errs):
    w = 1.0 / np.square(np.asarray(errs, float))
    return float((w * np.asarray(vals, float)).sum() / w.sum()), float(1.0 / np.sqrt(w.sum()))


def series(F, conf, q, cells, eq, stored=True):
    """The reading (one cell, a stored combination, or the weighted mean with the central fit's weights) -> central value, {key: value}."""
    C = F["configurations"][conf]
    keys = F["other_keys_in_the_order_of_the_lists"]
    if len(cells) == 1:
        b = C["cells"][str(cells[0])]
        return b["central"][q], dict(zip(keys, b["draws_" + q]))
    if stored:
        for b in C["combined"].values():
            if sorted(b["cells"]) == sorted(cells):
                return b["central_" + q]["mean"], dict(zip(keys, b["draws_" + q]))
    errs = [fit[conf]["variants"]["N"]["cells"][str(c)][eq] for c in cells]
    cen = wmean([C["cells"][str(c)]["central"][q] for c in cells], errs)[0]
    return cen, {k: wmean([C["cells"][str(c)]["draws_" + q][i] for c in cells], errs)[0] for i, k in enumerate(keys)}


def test(conf, cells, q, eq, label, judged):
    V = fit[conf]["variants"]
    val, stat = wmean([V["N"]["cells"][str(c)][q] for c in cells], [V["N"]["cells"][str(c)][eq] for c in cells])
    ups = conf.startswith("Ups")
    t = {"configuration": conf, "cells": cells, "label": label, "quantity": "delta" if q == "delta1e4" else "s", "judged": judged, "value": val, "stat": stat, "rows": {}}
    cen, dr = series(post, conf, q, cells, eq)
    t["posterior"] = float(np.std(list(dr.values()), ddof=1))
    t["posterior_mean_shift_listed_not_used"] = float(np.mean(list(dr.values())) - cen)
    cen, v = series(var, conf, q, cells, eq)
    t["rows"]["same-sign factor of the Z group rows"] = max(abs(v["kss1p5"] - cen), abs(v["kss2p0"] - cen))
    t["rows"]["|dxy| < 0.05 cm"] = abs(v["dxy"] - cen)
    t["rows"]["Z pass weight off (bound)"] = abs(v["noweight"] - cen)
    t["beside"] = {"window 1.5 sigma68": v["main_n1p5"] - cen, "window 2.5 sigma68": v["main_n2p5"] - cen, "frozen window": v["main_frozen"] - cen, "without the rule": v["record"] - cen}
    cen, v = series(jm, conf, q, cells, eq)
    t["rows"]["J/psi pass map (largest of three alternatives)"] = max(abs(v[k] - cen) for k in ("jtable", "jwide", "jshare"))
    t["beside"]["J/psi pass map on / off"] = v["jnopass"] - cen
    lc, qc = QB[conf]["line_cells"], QB[conf]["quad_cells"]
    bound = [c for c in cells if qc[str(c)]["at_bound"]]
    a = wmean([lc[str(c)][q] for c in cells], [lc[str(c)][eq] for c in cells])[0]
    b = wmean([qc[str(c)][q] for c in cells], [qc[str(c)][eq] for c in cells])[0]
    t["rows"]["background shape of the spectrum fit"] = None if bound else abs(b - a)
    t["quadratic_fit_at_its_bound_in_cells"] = bound
    t["rows"]["Z truth: left after the width convention (6.6 MeV)"] = 0.66 * abs(v["ztruth10"] - cen)
    expect = 0.0 if q == "delta1e4" else 1.0
    if ups and q == "delta1e4":
        expect = POLE
        t["rows"]["total radiation changed by 20 %"] = FSR
        t["rows"]["error of the pole correction"] = POLE_ERR
    # the rows of section 9 that the rehearsal left out
    nop = V["Nnp" if "Nnp" in V else "N_nopass"]["cells"]
    t["rows"]["the resonance's own pass numbers off (bound)"] = abs(wmean([nop[str(c)][q] for c in cells], [nop[str(c)][eq] for c in cells])[0] - val)
    if ups:
        nw = fit[NOWEIGHT[conf]]["variants"]["N"]["cells"]
        t["rows"]["Upsilon pT weight off (bound)"] = abs(wmean([nw[str(c)][q] for c in cells], [nw[str(c)][eq] for c in cells])[0] - val)
    t["rows"]["Z truth: our generator's switches (bound 9.2 MeV)"] = 0.92 * abs(v["ztruth10"] - cen)
    t["rows_without_a_number"] = [k for k, r in t["rows"].items() if r is None or not np.isfinite(r)]      # quadratic fit at its bound, or a variant's fit that ran away
    t["rows"] = {k: (None if k in t["rows_without_a_number"] else r) for k, r in t["rows"].items()}
    tot = lambda names: float(np.sqrt(stat ** 2 + t["posterior"] ** 2 + sum(r ** 2 for k, r in t["rows"].items() if r is not None and (names is None or k in names))))
    t["expectation"], t["total_B"], t["total"] = expect, tot(B_ROWS), tot(None)
    t["pull_stat_only"], t["pull_B"], t["pull"] = (val - expect) / stat, (val - expect) / t["total_B"], (val - expect) / t["total"]
    return t


out = {"label": "probe; G4 on readings already seen, error assembled as decided on 2026-12-10; NOT a judgment", "line": LINE, "rows_of_assembly_B": list(B_ROWS), "tests": [], "beside": []}
for conf in (PSI, UPS):
    judged = [int(c) for c in asim[conf]["judged"]]
    for c in [int(k) for k in fit[conf]["variants"]["N"]["cells"]]:
        for q, eq in QUANT:
            out["tests" if c in judged else "beside"].append(test(conf, [c], q, eq, "cell %d" % c, c in judged))
    for q, eq in QUANT:
        out["tests"].append(test(conf, judged, q, eq, "combined, judged cells", True))
for q, eq in QUANT:
    out["beside"].append(test(UPS, BARREL, q, eq, "combined, four barrel cells (2, 3, 7, 8)", False))
    out["beside"].append(test(UPS, OTHER, q, eq, "combined, four cells with a muon at |eta| >= 1.2", False))
    out["beside"].append(test(UPS_RULE, [18], q, eq, "cell 18, rule on both signs", False))
    out["beside"].append(test(UPS_RULE, [int(c) for c in asim[UPS_RULE]["judged"]], q, eq, "combined, rule on both signs", False))
J, Z = fit["Jpsi|rule, SS all"]["variants"]["N"], fit["Z|glob, SS all"]["variants"]["N"]
out["closure_of_the_training_resonances_listed_not_in_the_error"] = {
    "J/psi": {"delta1e4": J["combined_delta1e4"], "s": J["combined_s"]}, "Z": {"delta1e4": Z["combined_delta1e4"], "s": Z["combined_s"]}}

T = out["checks"] = {}
ref = {(conf, str(t["cell"]), t["quantity"]): t for conf in (PSI, UPS) for t in REH["configurations"][conf]["tests"]}
worst = {"value": 0.0, "stat": 0.0, "posterior": 0.0, "pull_B": 0.0}
for t in out["tests"]:
    r = ref[(t["configuration"], "combined" if len(t["cells"]) > 1 else str(t["cells"][0]), t["quantity"])]
    worst["value"] = max(worst["value"], abs(t["value"] - r["value"]) / abs(r["value"]))
    worst["stat"] = max(worst["stat"], abs(t["stat"] - r["stat"]) / r["stat"])
    worst["posterior"] = max(worst["posterior"], abs(t["posterior"] - r["posterior"]) / r["posterior"])
    worst["pull_B"] = max(worst["pull_B"], abs(t["pull_B"] - r["pull"]))
T["KG1"] = {"largest_differences": worst, "pass": bool(max(worst.values()) < 1e-9)}
comb = []
for conf, cells in ((PSI, [int(c) for c in asim[PSI]["judged"]]), (UPS, [int(c) for c in asim[UPS]["judged"]]), (UPS_RULE, [int(c) for c in asim[UPS_RULE]["judged"]])):
    for q, eq in QUANT:
        a = np.std(list(series(post, conf, q, cells, eq, stored=True)[1].values()), ddof=1)
        b = np.std(list(series(post, conf, q, cells, eq, stored=False)[1].values()), ddof=1)
        comb.append({"configuration": conf, "quantity": q, "stored_combination": float(a), "weights_of_the_central_fit": float(b), "ratio": float(b / a)})
T["KG2"] = {"combinations": comb, "pass": bool(all(abs(c["ratio"] - 1.0) < 0.10 for c in comb))}
summ = {}
for name, key in (("B", "pull_B"), ("ALL", "pull")):
    above = [[t["configuration"].split("|")[0], t["label"], t["quantity"], round(t[key], 2)] for t in out["tests"] if abs(t[key]) >= LINE]
    big = max(out["tests"], key=lambda t: abs(t[key]))
    summ[name] = {"above_the_line": above, "largest": [big["configuration"].split("|")[0], big["label"], big["quantity"], big[key]]}
out["summary"] = {"tests": len(out["tests"]), "assemblies": summ, "largest_stat_only": max(abs(t["pull_stat_only"]) for t in out["tests"]),
                  "combined": {"%s %s" % (t["configuration"].split("|")[0], t["quantity"]): {"stat_only": t["pull_stat_only"], "B": t["pull_B"], "ALL": t["pull"]}
                               for t in out["tests"] if len(t["cells"]) > 1}}
ok = lambda s: bool(not s["above_the_line"] and s["largest"][0] == "Ups" and s["largest"][1].startswith("combined") and s["largest"][2] == "delta" and 1.8 <= abs(s["largest"][3]) <= 2.0)
T["PD1"] = {"B": summ["B"], "ALL": summ["ALL"], "hit": bool(ok(summ["B"]) and ok(summ["ALL"]))}
bar = {t["quantity"]: t for t in out["beside"] if t["label"].startswith("combined, four barrel cells")}
T["PD2"] = {"delta_pull": bar["delta"]["pull"], "s_pull": bar["s"]["pull"], "hit": bool(2.0 <= bar["delta"]["pull"] <= 3.0 and abs(bar["s"]["pull"]) <= 1.0)}
ch = [(abs(t["pull"] - t["pull_B"]), t) for t in out["tests"]]
exc = lambda t: t["configuration"] == UPS and t["quantity"] == "s"
T["PD3"] = {"largest_change_outside_the_Upsilon_s": max(c for c, t in ch if not exc(t)), "largest_change_of_an_Upsilon_s": max(c for c, t in ch if exc(t)),
            "hit": bool(max(c for c, t in ch if not exc(t)) <= 0.15)}
json.dump(out, open(os.path.join(HERE, "g4d.json"), "w", encoding="utf-8"), indent=1, default=float)


def show(t):
    rows = " ".join("%s" % ("-" if v is None else "%.3g" % v) for v in t["rows"].values())
    print("   %-5s %-48s %-5s value %+8.4f expect %+.3f | stat %.4f post %.4f rows [%s] | total B %.4f ALL %.4f | pull stat %+5.2f  B %+5.2f  ALL %+5.2f%s"
          % (t["configuration"].split("|")[0], t["label"], t["quantity"], t["value"], t["expectation"], t["stat"], t["posterior"], rows, t["total_B"], t["total"],
             t["pull_stat_only"], t["pull_B"], t["pull"], "" if not t["quadratic_fit_at_its_bound_in_cells"] else "   (quadratic background at its bound in %s: that row left out)" % t["quadratic_fit_at_its_bound_in_cells"]))


print("rows, in order: " + " | ".join(out["tests"][-1]["rows"].keys()))
print("the %d tests (line %.3f):" % (len(out["tests"]), LINE))
for t in out["tests"]:
    show(t)
print("beside (not judged):")
for t in out["beside"]:
    show(t)
print("closure of the training resonances (listed, not in the error): " + json.dumps(out["closure_of_the_training_resonances_listed_not_in_the_error"]))
print("summary: " + json.dumps(out["summary"], default=float))
print("checks: " + json.dumps(T, default=float))
