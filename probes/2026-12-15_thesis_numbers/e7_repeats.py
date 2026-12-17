# -*- coding: utf-8 -*-
"""Numbers that are printed a second time (Conclusion, appendices), and the agreements listed in Table E.3.
Imports the chapter files first: a repeated number is compared with the raw value that its first place used."""
import e1_diagnosis  # noqa: F401
import e2_boundary   # noqa: F401
import numcheck as N
from numcheck import R, num


def again(text, part_of_source):
    """Use the raw value of the entry with the same printed number whose source contains `part_of_source`."""
    printed = text[text.index("[[") + 2:text.index("]]")]
    key = printed.replace("$", "").lstrip("+")
    hit = [e for e in N.ENTRIES if e["ok"] and e["printed"].replace("$", "").lstrip("+") == key and part_of_source in e["source"]]
    vals = {round(e["value"], 12) for e in hit}
    assert len(vals) == 1, (text, part_of_source, vals)
    num(text, hit[0]["value"], hit[0]["source"] + " (repeated)")


B = "conditional_mean_correlation"
again("pair are correlated at $[[-0.999]]$, and the mean map", B)
again("the mean map of a single muon is off by [[20.9]] reference resolutions at the", "mean_map_error_over_sigma_ref")
again("reference resolutions at the $\\Jpsi$ and [[10.1]] at the $\\Ups$. The distribution", "samples.upsilon1s")
again("the identity scores [[0.0357]] against a target of 0.04, while", "C2_identity_report")
again("the single muon is off by [[20.9]] reference resolutions (Section", "mean_map_error_over_sigma_ref")
again("are correlated at $[[+0.83]]$ to $+0.995$ (Section", "mean over ten runs")
again("are correlated at $+0.83$ to $[[+0.995]]$ (Section", "mean over ten runs")
again("With the same fit on both sides the ratio is [[1.20]] (Section", "component_response")
again("model on the bench the peak is [[81]]\\MeV{} low.", "component_response")
again("because of an index error in a plotting script. The right value is [[0.84]].", "pair_mass.total_ratio")
again("the mass fixes the difference to $[[7.0]]\\times10^{-5}$ and leaves the sum open (Section", "FSH2")
again("Test bench: $[[20.9]]$, $10.1$, $-0.999$, 0.84 &", "mean_map_error_over_sigma_ref")
again("Test bench: $20.9$, $[[10.1]]$, $-0.999$, 0.84 &", "samples.upsilon1s")
again("Test bench: $20.9$, $10.1$, $[[-0.999]]$, 0.84 &", B)
again("Test bench: $20.9$, $10.1$, $-0.999$, [[0.84]] &", "pair_mass.total_ratio")
again("Slice noise: $[[1.2]]\\times10^{-4}$ &", "slice_noise_probe" if any("slice_noise_probe" in e["source"] and e["printed"] == "1.2" for e in N.ENTRIES) else "propagation")
again("\\\\ [[16]] of 20 and 15 of 20 slices &", "same_estimator_rerun")
again("\\\\ 16 of 20 and [[15]] of 20 slices &", "same_estimator_rerun")
again("Constant term [[0.14]]--0.91\\%; 0.64\\% &", "fisher_common_mode")
again("Constant term 0.14--[[0.91]]\\%; 0.64\\% &", "fisher_common_mode")
again("Constant term 0.14--0.91\\%; [[0.64]]\\% &", "fixed_total_nominal")

# Table E.3: how far the second computations agree
K = "probes/2026-12-02_fitrev1_kit/compare_FITREV%d.json"
x = max(v["largest"] for i in (1, 2) for k, v in R(K % i)["arrays"].items() if v.get("class") == "x")
num("Solutions agree within $[[2.5]]\\times10^{-5}$ of an error", x / 1e-5, (K % 1) + ", FITREV2 -> arrays of class x, largest", "max")
whole = [b["max_abs_over_max_ref"] for i in (1, 2) for f_, v in R("probes/2026-12-09_dsrev1_kit/compare_report_DSREV%d.json" % i).items()
         if f_.endswith(".npz") and "arrays" in v for b in v["arrays"].values() if isinstance(b.get("max_abs_over_max_ref"), (int, float))]
num("From the muon pairs. Agreement within $[[3.5]]\\times10^{-15}$", max(whole) / 1e-15, "probes/2026-12-09_dsrev1_kit/compare_report_DSREV1.json, DSREV2 -> *.npz arrays.*.max_abs_over_max_ref, largest", "max")
f = R("task_book/FGREV1_dispatch/compare_FGREV1_full.json")["solution.own_minus_stored_in_posterior_errors_max"]
num("Solutions agree within $[[3.3]]\\times10^{-12}$ of an error", f / 1e-12, "task_book/FGREV1_dispatch/compare_FGREV1_full.json -> solution.own_minus_stored_in_posterior_errors_max")


def rel(o):
    if isinstance(o, dict):
        return max([o["max_rel"]] if isinstance(o.get("max_rel"), (int, float)) else [0.0] + [rel(v) for v in o.values()])
    return max([rel(v) for v in o] + [0.0]) if isinstance(o, list) else 0.0


num("From the generator samples. Agreement within $[[1.4]]\\times10^{-13}$", max(rel(R("task_book/TMREV1_dispatch/compare_TMREV%d_full.json" % i)) for i in (1, 2)) / 1e-13,
    "task_book/TMREV1_dispatch/compare_TMREV1_full.json, TMREV2 -> largest max_rel")

a = {(m["arch"], m["seed"]): m["c2st"]["auc"] for m in R("probes/2026-12-11_idn_c2st/idn_c2st.json")["models"] if m["training"] == "unpaired"}
b = {(m["arch"], m["seed"]): m["metrics"]["auc"] for m in R("probes/2026-12-11_idn_c2st_rev1/idn_c2st_rev1.json")["models"] if m["training"] == "unpaired"}
assert len(a) == len(b) == 70 and set(a) == set(b)
import numpy as np  # noqa: E402
num("the areas under the curve are correlated at [[0.9923]]", np.corrcoef([a[k] for k in a], [b[k] for k in a])[0, 1],
    "idn_c2st.json models.*.c2st.auc against idn_c2st_rev1.json models.*.metrics.auc, 70 unpaired runs")
u6 = [r["test"] for r in R("studies/IDN-B6/S4_unpaired_runs.json")["runs"]]
num("more than 0.05 (95\\%). In the endcap it differs by [[0.42]].", abs(np.mean([t["width_ratio_pos_end"] for t in u6]) - np.mean([t["width_ratio_neg_end"] for t in u6])),
    "studies/IDN-B6/S4_unpaired_runs.json -> runs.*.test.width_ratio_pos_end minus neg_end, means")
rw = np.load(N.ROOT / "probes/2026-12-04_phi_rows_in_the_joint_fit/pr_like_fit.npz")["rows"]
zr = rw[(rw[:, 0] == 0) & ((rw[:, 3] == 1) | (rw[:, 3] == 2))]
assert len(zr) == 96
num("for 96 rows, with residuals up to $\\pm[[350]]\\MeV$", 10 * round(100 * np.abs(zr[:, 5] - zr[:, 8]).max()), "probes/2026-12-04_phi_rows_in_the_joint_fit/pr_like_fit.npz -> rows, data mean minus model mean, classes 1 and 2 (largest %.0f MeV), rounded to ten" % (1000 * np.abs(zr[:, 5] - zr[:, 8]).max()))
