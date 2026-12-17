"""Round 8 summary table for rewriting the paper numbers (I8).

Every cell carries the source file and JSON key.  Values that are not
applicable to a setting are "---".  The table is written to
results/ml/round8_summary_for_paper.json and docs/round8_summary_for_paper.md.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ML = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
OUT = ML / "round8_summary_for_paper.json"
MD = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "round8_summary_for_paper.md"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def cell(value, source, key):
    return {"value": value, "source": source, "key": key}


def fmt(x, n=4):
    return ("%." + str(n) + "f") % x if isinstance(x, float) else str(x)


def main():
    g2 = load(ML / "fisher_error_sensitivity.json")
    sens0 = load(ML / "fisher_error_round8_nominal.json")
    sens0b = load(ML / "fisher_error_round8_nominal_base.json")
    sensv = load(ML / "fisher_error_round8_variant.json")
    sensvb = load(ML / "fisher_error_round8_variant_base.json")
    fn = load(ML / "fsr_fisher_round8_nominal.json")["shifted"]
    fv = load(ML / "fsr_fisher_round8_variant.json")["shifted"]
    agg = load(ML / "fsr_consistent_round8.json")
    famn = load(ML / "fsr_family_round8_nominal.json")
    famv = load(ML / "fsr_family_round8_variant.json")
    noq = load(ML / "prior_arm_round8_noqed.json")
    qed = load(ML / "prior_arm_round8_qed.json")
    ensn = load(ML / "ensemble_bias_round8_noqed.json")
    ensq = load(ML / "ensemble_bias_round8_qed.json")
    fixedn = agg["fixed_total_nominal"]
    fixedv = agg["fixed_total_variant"]

    net = agg["network"]
    net_hist = [r["closure"]["n_pass"] for r in net]
    net_soft = [r["soft_closure"]["pass_soft_fit"] for r in net]
    net_soft_ff = [r["soft_closure"]["pass_fit_fit"] for r in net]
    net_ho_s = [r["heldout_soft"]["pass"] for r in net]
    net_ho_h = [r["heldout_hist"]["pass"] for r in net]
    net_final = [r["final_loss"] for r in net]
    net_minratio = [r["min_loss_over_delivered"] for r in net]
    famn_soft = [s["pass"] for s in famn["soft"]["per_seed"]]
    famn_hist = [s["pass"] for s in famn["hist"]["per_seed"]]
    famv_soft = [s["pass"] for s in famv["soft"]["per_seed"]]
    famv_hist = [s["pass"] for s in famv["hist"]["per_seed"]]
    # network training residual from fit report per_bin
    net_res = []
    for seed in (0, 1, 2):
        d = load(ML / ("fit_report_r8_fsr_s%d.json" % seed))
        rows = [r for r in d["per_bin"] if r["region"] == "jpsi" and r["ipt"] in (1, 2, 3)]
        x = [abs(r["sigma_sim"] / r["sigma_meas"] - 1) * 100 for r in rows]
        net_res.append((st.median(x), max(x)))
    res_nom_fam = famn["training_residual"]
    res_var_fam = famv["training_residual"]
    peak = load(ML / "fsr_peak_shift_round8_nominal.json")["regions"]
    jpeak = 100 * abs(peak["jpsi"]["shift_mev"]) / abs(peak["jpsi"]["anchor"]["mu_minus_pdg_mev"])
    upeak = 100 * abs(peak["ups1s"]["shift_mev"]) / abs(peak["ups1s"]["anchor"]["mu_minus_pdg_mev"])

    ENS = (ML / "ensemble_bias_round8_noqed.json").as_posix().split("dimuon_anchor/")[-1]
    rows = []

    def add(quantity, paper, g2c, nom, var, g2n, g2v):
        rows.append({"quantity": quantity, "paper": paper, "g2": g2c,
                     "fsr_nominal": nom, "fsr_variant": var,
                     "g2_plus_fsr_nominal": g2n, "g2_plus_fsr_variant": g2v})

    paper = "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
    add("a0 marginal at theta0 (%)",
        cell("0.17", paper, "Section III B / Table I text"),
        cell(fmt(g2["marginals_with_syst_pct"][0], 3), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json", "marginals_with_syst_pct[0]"),
        cell("---", "", ""), cell("---", "", ""), cell("---", "", ""), cell("---", "", ""))
    add("a0 marginal at the fit point, rho fixed (%)",
        cell("0.12", paper, "Section III B"),
        cell("---", "", ""),
        cell(fmt(fn["a0_marg_pct_rho_fixed"], 4), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_nominal.json", "shifted.a0_marg_pct_rho_fixed"),
        cell(fmt(fv["a0_marg_pct_rho_fixed"], 4), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_variant.json", "shifted.a0_marg_pct_rho_fixed"),
        cell(fmt(sens0["marginals_with_syst_pct"][0], 4), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal.json", "marginals_with_syst_pct[0]"),
        cell(fmt(sensv["marginals_with_syst_pct"][0], 4), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant.json", "marginals_with_syst_pct[0]"))
    add("b marginal (%)",
        cell("1.66 / 1.87", paper, "Section III B"),
        cell(fmt(g2["marginals_with_syst_pct"][1], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json", "marginals_with_syst_pct[1]"),
        cell(fmt(fn["marginals_pct_free_rho"][1], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_nominal.json", "shifted.marginals_pct_free_rho[1]"),
        cell(fmt(fv["marginals_pct_free_rho"][1], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_variant.json", "shifted.marginals_pct_free_rho[1]"),
        cell(fmt(sens0["marginals_with_syst_pct"][1], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal.json", "marginals_with_syst_pct[1]"),
        cell(fmt(sensv["marginals_with_syst_pct"][1], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant.json", "marginals_with_syst_pct[1]"))
    add("sigma_eta, sigma_phi marginals (%)",
        cell("40 / 393", paper, "Section III B"),
        cell("%.1f / %.1f" % tuple(g2["marginals_with_syst_pct"][2:]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json", "marginals_with_syst_pct[2], [3]"),
        cell("%.1f / %.1f" % tuple(fn["marginals_pct_free_rho"][2:]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_nominal.json", "shifted.marginals_pct_free_rho[2], [3]"),
        cell("%.1f / %.1f" % tuple(fv["marginals_pct_free_rho"][2:]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_fisher_round8_variant.json", "shifted.marginals_pct_free_rho[2], [3]"),
        cell("%.1f / %.1f" % tuple(sens0["marginals_with_syst_pct"][2:]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal.json", "marginals_with_syst_pct[2], [3]"),
        cell("%.1f / %.1f" % tuple(sensv["marginals_with_syst_pct"][2:]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant.json", "marginals_with_syst_pct[2], [3]"))
    add("best-4 / floor, and the four cells",
        cell("1.13", paper, "Section III B"),
        cell(fmt(g2["best4_over_floor_with_syst"], 3) + " (cells changed)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json", "best4_over_floor_with_syst, best4_cells_changed"),
        cell(fmt(sens0b["best4_over_floor_with_syst"], 4) + " " + str(sens0b["best4_cells_with_syst"][0]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal_base.json", "best4_over_floor_with_syst, best4_cells_with_syst[0]"),
        cell(fmt(sensvb["best4_over_floor_with_syst"], 4) + " " + str(sensvb["best4_cells_with_syst"][0]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant_base.json", "best4_over_floor_with_syst, best4_cells_with_syst[0]"),
        cell(fmt(sens0["best4_over_floor_with_syst"], 4) + " " + str(sens0["best4_cells_with_syst"][0]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal.json", "best4_over_floor_with_syst, best4_cells_with_syst[0]"),
        cell(fmt(sensv["best4_over_floor_with_syst"], 4) + " " + str(sensv["best4_cells_with_syst"][0]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant.json", "best4_over_floor_with_syst, best4_cells_with_syst[0]"))
    add("median-4 / floor",
        cell("50", paper, "Section III B"),
        cell(fmt(g2["median4_over_floor_with_syst"], 1), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json", "median4_over_floor_with_syst"),
        cell(fmt(sens0b["median4_over_floor_with_syst"], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal_base.json", "median4_over_floor_with_syst"),
        cell(fmt(sensvb["median4_over_floor_with_syst"], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant_base.json", "median4_over_floor_with_syst"),
        cell(fmt(sens0["median4_over_floor_with_syst"], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_nominal.json", "median4_over_floor_with_syst"),
        cell(fmt(sensv["median4_over_floor_with_syst"], 2), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_round8_variant.json", "median4_over_floor_with_syst"))
    add("a0 interval at fixed total width (%)",
        cell("0.14-0.91", paper, "Section III B"),
        cell("---", "", ""),
        cell("%.3f-%.3f" % (fixedn["a0_lo_pct"], fixedn["a0_hi_pct"]), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json", "fixed_total_nominal"),
        cell("%.3f-%.3f" % (fixedv["a0_lo_pct"], fixedv["a0_hi_pct"]), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json", "fixed_total_variant"),
        cell("same as FSR nominal (fixed-total is not error-driven)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json", "fixed_total_nominal"),
        cell("same as FSR variant (fixed-total is not error-driven)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json", "fixed_total_variant"))
    add("closure passes (histogram / soft, of 36)",
        cell("21 / 30", paper, "Section III C"),
        cell("---", "", ""),
        cell("%s / %s (per seed)" % ("/".join(map(str, net_hist)), "/".join(map(str, net_soft))),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json", "network[*].closure.n_pass, network[*].soft_closure.pass_soft_fit"),
        cell("---", "", ""),
        cell("---", "", ""), cell("---", "", ""))
    add("held-out soft: family / network (of 20)",
        cell("16 / 15", paper, "Section III C / Table I"),
        cell("---", "", ""),
        cell("%d / %s" % (famn["table1_family"]["soft"]["pass"], "/".join(map(str, net_ho_s))),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_nominal.json; results/ml/fsr_consistent_round8.json", "table1_family.soft.pass; network[*].heldout_soft.pass"),
        cell("%d / %s (network same)" % (famv["table1_family"]["soft"]["pass"], "/".join(map(str, net_ho_s))),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_variant.json", "table1_family.soft.pass"),
        cell("---", "", ""), cell("---", "", ""))
    add("held-out histogram: family / network (of 20)",
        cell("14 / 11", paper, "Section III C / Table I"),
        cell("---", "", ""),
        cell("%d / %s" % (famn["table1_family"]["hist"]["pass"], "/".join(map(str, net_ho_h))),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_nominal.json; results/ml/fsr_consistent_round8.json", "table1_family.hist.pass; network[*].heldout_hist.pass"),
        cell("%d / %s (network same)" % (famv["table1_family"]["hist"]["pass"], "/".join(map(str, net_ho_h))),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_variant.json", "table1_family.hist.pass"),
        cell("---", "", ""), cell("---", "", ""))
    add("training residual, network / family (median, max; %)",
        cell("0.47 / 4.5", paper, "Table I / Section III C"),
        cell("---", "", ""),
        cell("%.2f-%.2f (max %.2f) / %.2f (max %.2f)" % (
            min(x[0] for x in net_res), max(x[0] for x in net_res),
            max(x[1] for x in net_res), res_nom_fam["family_median_pct"], res_nom_fam["family_max_pct"]),
            "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_r8_fsr_s*.json; results/ml/fsr_family_round8_nominal.json",
            "per_bin sigma_sim/sigma_meas; training_residual"),
        cell("network same / %.2f (max %.2f)" % (res_var_fam["family_median_pct"], res_var_fam["family_max_pct"]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_variant.json", "training_residual"),
        cell("---", "", ""), cell("---", "", ""))
    add("FSR-attributed peak-shift fraction, J/psi, Upsilon (%)",
        cell("--- (round 7: 62 / 52)", "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND7_FSR_PRIOR_STATUS_2026-11-07.md", "H7"),
        cell("---", "", ""),
        cell("%.1f / %.1f" % (jpeak, upeak), "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_peak_shift_round8_nominal.json", "regions.jpsi.shift_mev, regions.jpsi.anchor.mu_minus_pdg_mev; same for ups1s"),
        cell("---", "", ""), cell("---", "", ""), cell("---", "", ""))
    def ens_cell(e, src):
        r = e["ratio_prior_over_data"]
        worst = max(abs(1 - r["min"]), abs(1 - r["max"]))
        return cell("%.2f (worst %.2f)" % (100 * abs(1 - r["median"]), 100 * worst), src,
                    "ratio_prior_over_data.median/min/max")
    add("two-ensemble width difference (median, worst; %)",
        cell("2.7 (worst 64), 42% of cells", paper, "Section III A"),
        cell("---", "", ""),
        ens_cell(ensn, "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias_round8_noqed.json"),
        ens_cell(ensq, "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias_round8_qed.json"),
        cell("---", "", ""), cell("---", "", ""))
    add("prior-arm closure (3 seeds, of 36)",
        cell("24", paper, "Section III A"),
        cell("---", "", ""),
        cell("%s (median %d)" % ("/".join(str(r["n_pass"]) for r in noq["rows"]), noq["pass_median"]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_arm_round8_noqed.json", "rows[*].n_pass, pass_median"),
        cell("%s (median %d)" % ("/".join(str(r["n_pass"]) for r in qed["rows"]), qed["pass_median"]),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_arm_round8_qed.json", "rows[*].n_pass, pass_median"),
        cell("---", "", ""), cell("---", "", ""))
    add("prior-arm |eta|>1.8 deviation and eta slope",
        cell("12-31%; -0.046", paper, "Section III A"),
        cell("---", "", ""),
        cell("%.1f-%.1f%%; %s" % (
            100 * min(r["forward_dev_range"][0] for r in noq["rows"]),
            100 * max(r["forward_dev_range"][1] for r in noq["rows"]),
            "/".join("%+.3f+/-%.3f" % (r["eta_slope"]["slope"], r["eta_slope"]["slope_err"]) for r in noq["rows"])),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_arm_round8_noqed.json", "rows[*].forward_dev_range, eta_slope.slope/slope_err"),
        cell("%.1f-%.1f%%; %s" % (
            100 * min(r["forward_dev_range"][0] for r in qed["rows"]),
            100 * max(r["forward_dev_range"][1] for r in qed["rows"]),
            "/".join("%+.3f+/-%.3f" % (r["eta_slope"]["slope"], r["eta_slope"]["slope_err"]) for r in qed["rows"])),
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_arm_round8_qed.json", "rows[*].forward_dev_range, eta_slope.slope/slope_err"),
        cell("---", "", ""), cell("---", "", ""))

    record = {
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/round8_summary.py",
        "columns": ["paper", "g2", "fsr_nominal", "fsr_variant", "g2_plus_fsr_nominal", "g2_plus_fsr_variant"],
        "notes": {
            "paper": "values quoted in paper/main.tex",
            "g2": "Round-6 G2 per-cell error model at theta0 (bootstrap multiplier and background-order term)",
            "fsr_nominal": "nominal pT-independent particle-gun kernel; base measured errors for Fisher rows",
            "fsr_variant": "variant pair-pT kernel; base measured errors for Fisher rows",
            "g2_plus_fsr": "G2 error model evaluated at the FSR family median point",
        },
        "rows": rows,
    }
    OUT.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("wrote", OUT)

    lines = ["# Round 8 numbers for the paper", "",
             "Generated by code/ml/round8_summary.py. Values are strings; every cell in the JSON carries its source file and key. Marginal rows are percentages of the parameter value; Fisher rows at the FSR point use measured errors, the G2+FSR columns use the G2 inflated errors.", "",
             "| quantity | paper | G2 | FSR nominal | FSR variant | G2+FSR nominal | G2+FSR variant |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        vals = [r[k]["value"] for k in ("paper", "g2", "fsr_nominal", "fsr_variant", "g2_plus_fsr_nominal", "g2_plus_fsr_variant")]
        lines.append("| %s | %s |" % (r["quantity"], " | ".join(vals)))
    lines += ["", "## Sources", ""]
    for r in rows:
        parts = []
        for k in ("paper", "g2", "fsr_nominal", "fsr_variant", "g2_plus_fsr_nominal", "g2_plus_fsr_variant"):
            c = r[k]
            if c.get("source"):
                parts.append("%s: %s [%s]" % (k, c["source"], c.get("key", "")))
        lines.append("- %s: %s" % (r["quantity"], "; ".join(parts)))
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", MD)


if __name__ == "__main__":
    main()
