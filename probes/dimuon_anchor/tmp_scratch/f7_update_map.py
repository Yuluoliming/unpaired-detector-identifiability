from pathlib import Path
import shutil
import yaml

p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml")
shutil.copyfile(p, "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_f7")
m = yaml.safe_load(p.read_text(encoding="utf-8"))

T1 = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json"
Q = m["quantities"]

def src(path, desc):
    return {
        "kind": "json",
        "file": T1,
        "path": path,
    }

# soft-arm paired pass difference
q = Q["paired_pass_diff"]
q["description"] = ("paired pass-fraction difference network minus family under the "
                   "soft estimator, point estimate from the same per-cell values as Table I")
q["source"] = src(["table1", "soft_core", "delta_pass_point"], q["description"])
q.pop("reason", None)
for name, idx in (("paired_pass_ci_low", 0), ("paired_pass_ci_high", 1)):
    q = Q[name]
    q["description"] = ("95% paired pass-fraction difference interval, soft estimator, "
                        "same per-cell values as Table I")
    q["source"] = src(["table1", "soft_core", "delta_pass_bootstrap", "ci95", idx],
                      q["description"])
    q.pop("reason", None)

# soft-arm mean log^2 difference: point estimate is the Table I difference
q = Q["paired_mean_diff"]
q["description"] = ("paired mean-log-squared difference network minus family under the "
                   "soft estimator, point estimate from the same per-cell values as Table I")
q["source"] = src(["table1", "soft_core", "delta_mean_log_sq_point"], q["description"])
q.pop("reason", None)
for name, idx in (("paired_mean_ci_low", 0), ("paired_mean_ci_high", 1)):
    q = Q[name]
    q["description"] = ("95% paired mean-log-squared difference interval, soft estimator, "
                        "same per-cell values as Table I")
    q["source"] = src(["table1", "soft_core", "delta_mean_log_sq_bootstrap", "ci95", idx],
                      q["description"])
    q.pop("reason", None)

# fraction of resamples
q = Q["paired_fraction_raw"]
q["description"] = ("fraction of paired bootstrap resamples in which the network has the "
                   "lower mean squared log ratio, soft estimator, same cells as Table I")
q["source"] = src(["table1", "soft_core", "delta_mean_log_sq_bootstrap",
                   "fraction_network_better"], q["description"])
q.pop("reason", None)

# discordant counts (paper uses the soft arm)
for name, key in (("family_only", "family_only"), ("network_only", "network_only")):
    q = Q[name]
    q["description"] = ("number of discordant cells passed by the family but not the "
                       "network under the soft estimator" if key == "family_only" else
                       "number of discordant cells passed by the network but not the "
                       "family under the soft estimator")
    q["source"] = src(["table1", "soft_core", "discordant", key], q["description"])
    q.pop("reason", None)

# delivered histogram arm
q = Q["delivered_pass_diff"]
q["description"] = ("paired pass-fraction difference network histogram row minus family "
                   "histogram row (11/20 - 15/20); negative means fewer passes")
q["source"] = src(["table1", "delivered_hist", "delta_pass_point"], q["description"])
q.pop("reason", None)
for name, idx in (("delivered_pass_ci_low", 0), ("delivered_pass_ci_high", 1)):
    q = Q[name]
    q["description"] = ("95% paired pass-fraction difference interval, histogram estimators, "
                        "network minus family")
    q["source"] = src(["table1", "delivered_hist", "delta_pass_bootstrap", "ci95", idx],
                      q["description"])
    q.pop("reason", None)

q = Q["delivered_mean_diff"]
q["description"] = ("paired mean-log-squared difference network histogram row minus family "
                   "histogram row, point estimate from the same per-cell values as Table I")
q["source"] = src(["table1", "delivered_hist", "delta_mean_log_sq_point"], q["description"])
q.pop("reason", None)
for name, idx in (("delivered_mean_ci_low", 0), ("delivered_mean_ci_high", 1)):
    q = Q[name]
    q["description"] = ("95% paired mean-log-squared difference interval, histogram estimators, "
                        "network minus family")
    q["source"] = src(["table1", "delivered_hist", "delta_mean_log_sq_bootstrap", "ci95", idx],
                      q["description"])
    q.pop("reason", None)

# anchors and occurrence rows
new_pairs = {
    "and a mean-$\\log^2$ difference of $-0.00038$ with interval":
        "and a mean-$\\log^2$ difference of $-0.00057$ with interval",
    "difference of $-0.00038$ with interval $[-0.0088,+0.0067]$":
        "difference of $-0.00057$ with interval $[-0.0088,+0.0067]$",
    "continuous loss favours the family by $+0.106$":
        "continuous loss favours the family by $+0.1095$",
    "favours the family by $+0.106$ $[+0.010,+0.290]$":
        "favours the family by $+0.1095$ $[+0.010,+0.290]$",
}
for q in m["quantities"].values():
    if "anchor" in q and q["anchor"] in new_pairs:
        q["anchor"] = new_pairs[q["anchor"]]
for o in m["occurrences"]:
    if "anchor" in o and o["anchor"] in new_pairs:
        o["anchor"] = new_pairs[o["anchor"]]
    if o.get("quantity") == "paired_mean_diff":
        o["text"] = "-0.00057"
    if o.get("quantity") == "delivered_mean_diff":
        o["text"] = "+0.1095"

p.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True, width=100000),
             encoding="utf-8")
print("updated", p, "bytes", p.stat().st_size)
