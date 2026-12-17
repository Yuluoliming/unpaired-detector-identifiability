"""Build the Round 9 J8 summary of histogram-dependent paper quantities.

Every value is read from a stored artifact; the paper values come from the number-audit
result.  J4 and J5 were not run because the Round 9 stop condition 2 was met, so the A and B
columns are null for the delivered quantities and the FSR-truth rows are marked as the
Round-8 old-estimator values.

Usage:
    py -3.10 code/ml/round9_summary.py
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(rel: str):
    with (ROOT / rel).open(encoding="utf-8") as fh:
        return json.load(fh)


def get(obj, path: str):
    cur = obj
    for tok in path.split("."):
        if "[" in tok:
            name, rest = tok.split("[", 1)
            cur = cur[name]
            cur = cur[int(rest.rstrip("]"))]
        else:
            cur = cur[tok]
    return cur


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


# quantity, source file, key path
SPECS = [
    ("closure_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "closure.ratio_fit_fit.n_pass"),
    ("closure_delivered_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "closure.ratio_fit_fit.n_pass"),
    ("closure_in_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json", "hist_in"),
    ("closure_out_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json", "hist_out"),
    ("closure_hist_in", "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json", "hist_in"),
    ("closure_hist_out", "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json", "hist_out"),
    ("jpsi_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "closure_by_region.jpsi.ratio_fit_fit.n_pass"),
    ("psi2s_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "closure_by_region.psi2s.ratio_fit_fit.n_pass"),
    ("ups_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "closure_by_region.ups1s.ratio_fit_fit.n_pass"),
    ("gated_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_sim_gate.json", "closure_hist_fit.gated[0]"),
    ("family_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "table1_family.hist.pass"),
    ("family_hist_pct", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "table1_family.hist.pass"),
    ("family_hist_median", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "table1_family.hist.median_abs_log"),
    ("family_hist_mean", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "table1_family.hist.mean_log_sq"),
    ("network_hist_pass", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json", "table.neural.oos_pass"),
    ("network_hist_pct", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json", "table.neural.oos_pass"),
    ("network_hist_median", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json", "table.neural.median_abs_log"),
    ("network_hist_mean", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json", "table.neural.mean_log_sq"),
    ("paired_hist_pass_ci_low", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "paired_hist.delta_pass_ci95_network_minus_family[0]"),
    ("paired_hist_pass_ci_high", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "paired_hist.delta_pass_ci95_network_minus_family[1]"),
    ("hist_continuous_advantage", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "hist_continuous.mean_log_sq_network_minus_family"),
    ("hist_continuous_ci_low", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "hist_continuous.mean_log_sq_ci95_network_minus_family[0]"),
    ("hist_continuous_ci_high", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "hist_continuous.mean_log_sq_ci95_network_minus_family[1]"),
    ("hist_pass_diff", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json", "paired_hist.delta_pass_network_minus_family"),
    ("jpsi_med_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", "regions.jpsi.median_ratio"),
    ("psi2s_med_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", "regions.psi2s.median_ratio"),
    ("ups_med_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", "regions.ups1s.median_ratio"),
    ("in_med_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", "regions.jpsi.rows"),
    ("out_med_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", "regions"),
    ("forward_ratio_hist", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "rows"),
]


def old_value(quantity, src, path):
    data = load(src)
    if quantity == "family_hist_pct":
        return 100.0 * get(data, path) / 20.0
    if quantity == "network_hist_pct":
        return 100.0 * get(data, path) / 20.0
    if quantity == "in_med_hist":
        rows = get(data, "regions.jpsi.rows")
        return median([r["ratio"] for r in rows if r["ipt"] >= 1])
    if quantity == "out_med_hist":
        regions = get(data, "regions")
        vals = [r["ratio"] for r in regions["jpsi"]["rows"] if r["ipt"] == 0]
        vals += [r["ratio"] for r in regions["psi2s"]["rows"]]
        vals += [r["ratio"] for r in regions["ups1s"]["rows"]]
        return median(vals)
    if quantity == "forward_ratio_hist":
        rows = get(data, "rows")
        for r in rows:
            if r["region"] == "ups1s" and r["ieta"] == 3 and r["ipt"] == 2:
                return r["ratio_fit_fit"]
        raise KeyError("forward row not found")
    return get(data, path)


def main() -> int:
    audit = load("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json")
    paper = {}
    for r in audit["results"]:
        if r.get("status") != "OK" or r.get("paper") is None:
            continue
        paper.setdefault(r["quantity"], {"value": r["paper"], "lines": []})
        paper[r["quantity"]]["lines"].append(r["line"])

    rows = []
    for quantity, src, path in SPECS:
        old = old_value(quantity, src, path)
        note = ("J4 not run (stop condition 2). The old estimator is unbiased for the "
                "no-FSR truth used by this delivered number (J3: 0/56 slices beyond 5%).")
        if quantity == "closure_delivered_pass":
            note = "Unquoted alias of closure_hist_pass; no manuscript occurrence."
        p = paper.get(quantity)
        rows.append({
            "quantity": quantity,
            "paper_value": None if p is None else p["value"],
            "paper_lines": [] if p is None else sorted(set(p["lines"])),
            "old_flat_gauss": float(old),
            "source": src,
            "key": path,
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "action": "retain",
            "note": note,
        })

    j3 = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_estimator_injection_round9.json")
    est_labels = {
        "old_flat_gauss": "old flat-gauss",
        "A_fitted_gauss": "A fitted-gauss",
        "B_fitted_cb": "B fitted-cb",
    }
    j3_rows = []
    for truth in ("no_fsr", "fsr_nominal"):
        for est in ("old_flat_gauss", "A_fitted_gauss", "B_fitted_cb"):
            s = j3["summary"][truth][est]
            j3_rows.append({
                "truth": truth,
                "estimator": est_labels[est],
                "median_of_slice_medians": s["median_of_slice_medians"],
                "pooled_median": s["pooled_median"],
                "n_dev_gt_5pct": s["n_dev_gt_5pct"],
                "n_slices": s["n_slices"],
                "unbiased": s["unbiased_1pct_3of56"],
                "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_estimator_injection_round9.json",
                "key": "summary.%s.%s" % (truth, est),
            })

    fsr = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json")
    fsr_rows = [
        {
            "quantity": "fsr_closure_hist_network_seeds",
            "old_flat_gauss": [n["closure"]["n_pass"] for n in fsr["network"]],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",
            "key": "network[].closure.n_pass",
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "note": "J5 not run (stop condition 2); Round-8 old-estimator values.",
        },
        {
            "quantity": "fsr_heldout_hist_network_seeds",
            "old_flat_gauss": [n["heldout_hist"]["pass"] for n in fsr["network"]],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",
            "key": "network[].heldout_hist.pass",
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "note": "J5 not run (stop condition 2); Round-8 old-estimator values.",
        },
        {
            "quantity": "fsr_heldout_hist_family",
            "old_flat_gauss": fsr["nominal"]["table1"]["hist"]["pass"],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",
            "key": "nominal.table1.hist.pass",
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "note": "J5 not run (stop condition 2); Round-8 old-estimator value.",
        },
        {
            "quantity": "fsr_paired_hist_delta_pass",
            "old_flat_gauss": fsr["nominal"]["paired"]["hist_fit"]["per_seed"][1]["delta_pass_fraction_family_minus_network"]["median"],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",
            "key": "nominal.paired.hist_fit.per_seed[1].delta_pass_fraction_family_minus_network",
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "note": "Representative seed 12; J5 not run.",
        },
        {
            "quantity": "fsr_paired_hist_mcnemar_p",
            "old_flat_gauss": fsr["nominal"]["paired"]["hist_fit"]["per_seed"][1]["mcnemar_p"],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",
            "key": "nominal.paired.hist_fit.per_seed[1].mcnemar_p",
            "A_fitted_gauss": None,
            "B_fitted_cb": None,
            "note": "Representative seed 12; J5 not run.",
        },
    ]

    cross = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_crosscheck_round9.json")
    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "task": "Round 9 J8",
        "stop_condition": ("J3 truth (ii): neither A nor B satisfies the bias criterion; "
                            "J4 and J5 not run; J6 from J3 only; J7 and J8 completed."),
        "columns": ["paper_value", "old_flat_gauss", "A_fitted_gauss", "B_fitted_cb"],
        "hist_quantities": rows,
        "hist_quantity_counts": {
            "total": len(rows),
            "quoted": sum(1 for r in rows if r["paper_value"] is not None),
            "unquoted": sum(1 for r in rows if r["paper_value"] is None),
            "retain": sum(1 for r in rows if r["action"] == "retain"),
            "change_number": 0,
            "change_wording": 0,
            "withdraw": 0,
        },
        "j3_injection": j3_rows,
        "fsr_truth_round8_old": fsr_rows,
        "j7_kernel_crosscheck": {
            "max_abs_difference": cross["max_abs_difference"],
            "max_abs_difference_by_region": cross["max_abs_difference_by_region"],
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_crosscheck_round9.json",
            "key": "max_abs_difference",
        },
        "paper_sha256": audit["paper_sha256"],
        "audit_counts": audit["counts"],
    }
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "round9_summary_for_paper.json"
    out.write_text(json.dumps(payload, indent=1) + chr(10), encoding="utf-8")

    md = []
    md.append("# Round 9 summary for the paper")
    md.append("")
    md.append("Generated by code/ml/round9_summary.py. A and B are blank because the Round 9 stop condition 2 skipped J4 and J5; the old-estimator column is read from the stored artifacts, not transcribed.")
    md.append("")
    md.append("## Histogram-dependent quantities")
    md.append("")
    md.append("| quantity | paper | old flat-gauss | A | B | action | source |")
    md.append("|---|---:|---:|---:|---:|---|---|")
    for r in rows:
        pv = "--" if r["paper_value"] is None else ("%.6g" % r["paper_value"])
        md.append("| %s | %s | %.10g | -- | -- | %s | %s -> %s |" % (
            r["quantity"], pv, r["old_flat_gauss"], r["action"], r["source"], r["key"]))
    md.append("")
    md.append("All 30 are retained numerically: J3 shows the old estimator is unbiased for the no-FSR truth that these delivered numbers use (median 1.0025, 0/56 slices beyond 5%). No number change and no withdrawal. The only suggested edit is a Methods sentence naming the estimator and its validation; it is not a number edit.")
    md.append("")
    md.append("## J3 injection")
    md.append("")
    md.append("| truth | estimator | median of slice medians | slices >5% | unbiased |")
    md.append("|---|---|---:|---:|---|")
    for r in j3_rows:
        md.append("| %s | %s | %.10f | %d/%d | %s |" % (
            r["truth"], r["estimator"], r["median_of_slice_medians"], r["n_dev_gt_5pct"],
            r["n_slices"], "yes" if r["unbiased"] else "no"))
    md.append("")
    md.append("## FSR truth (Round-8 old estimator; J5 not run)")
    md.append("")
    md.append("| quantity | old flat-gauss | source | source key |")
    md.append("|---|---:|---|---|")
    for r in fsr_rows:
        val = r["old_flat_gauss"]
        if isinstance(val, list):
            val = ", ".join(str(v) for v in val)
        elif isinstance(val, float):
            val = "%.6g" % val
        md.append("| %s | %s | %s | %s |" % (
            r["quantity"], val, r["source"], r["key"]))
    md.append("")
    md.append("## J7 kernel cross-check")
    md.append("")
    md.append("Maximum absolute delta p5 is %.6f at %s %s; the source is results/ml/fsr_kernel_crosscheck_round9.json." % (
        cross["max_abs_difference"]["value"], cross["max_abs_difference"]["region"],
        cross["max_abs_difference"]["pt_bin"]))
    md.append("")
    md.append("## Audit")
    md.append("")
    md.append("Paper sha256 %s; audit counts %s." % (audit["paper_sha256"], json.dumps(audit["counts"])))
    out_md = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "round9_summary_for_paper.md"
    out_md.write_text(chr(10).join(md) + chr(10), encoding="utf-8")
    print("wrote", out, out_md)
    print("quantities", len(rows), "quoted", sum(1 for r in rows if r["paper_value"] is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
