"""Post-process verify/T8a-r3/Y4_ladder_z.json into a closing report.

Adds a "closing_report" block with exactly the numbers the task book section 5
asks for (Z0 identity numbers, ladder width deviations, significant steps,
s-scan endpoints, old-kernel variant) so the Lead can quote the JSON directly.
Run after the central, resume and bootstrap passes.
"""
import json
import math
import os
import sys
from datetime import datetime, timezone, timedelta
_PT = timezone(timedelta(hours=-8))


def now():
    return datetime.now(_PT).isoformat(timespec="seconds")


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if hasattr(obj, "item"):
        return clean(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return obj
    return obj


def main(path):
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    steps = doc.get("steps", {})
    ladder = ["Z0", "Z1", "Z2a", "Z2b", "Z3a", "Z3b", "Z4"]
    o = (steps.get("O") or {}).get("fit_0p02")
    boot = doc.get("bootstrap") or {}
    bsteps = boot.get("steps") or {}
    bincs = boot.get("increments") or {}
    idt = doc.get("identity") or {}
    reb = idt.get("rebuild") or {}
    hist = idt.get("histogram") or {}
    rows = []
    prev_sig = None
    for nm in ladder:
        f = (steps.get(nm) or {}).get("fit_0p02")
        if not f:
            rows.append({"step": nm, "status": "missing_or_failed",
                         "error": (steps.get(nm) or {}).get("error")})
            continue
        row = {
            "step": nm,
            "mu": f["mu"], "sigma": f["sigma"],
            "mu_err_fit": f.get("mu_err"), "sigma_err_fit": f.get("sigma_err"),
            "chi2_ndf": f["chi2_ndf"], "converged": f["converged"],
            "at_bound": f["at_bound"], "errors_valid": f.get("errors_valid"),
            "rel_mu_pct_vs_O": 100.0 * (f["mu"] - o["mu"]) / o["mu"] if o else None,
            "rel_sigma_pct_vs_O": 100.0 * (f["sigma"] - o["sigma"]) / o["sigma"] if o else None,
        }
        if nm != "Z0" and prev_sig is not None and bincs.get(nm):
            row["increment_sigma_pp_central"] = bincs[nm].get("increment_sigma_pp_central")
            row["increment_sigma_pp_err"] = bincs[nm].get("increment_sigma_pp_err")
            row["increment_sigma_significance"] = bincs[nm].get("significance_sigma")
            row["significant_contribution"] = bincs[nm].get("significant_contribution")
            row["increment_mu_pp_central"] = bincs[nm].get("increment_mu_pp_central")
            row["increment_mu_pp_err"] = bincs[nm].get("increment_mu_pp_err")
        rows.append(row)
        prev_sig = f["sigma"]
    width_dev = {r["step"]: r.get("rel_sigma_pct_vs_O") for r in rows if r.get("sigma")}
    sig_steps = [r["step"] for r in rows if r.get("significant_contribution")]
    scan = doc.get("s_scan") or {}
    report = {
        "generated_at": now(),
        "source": os.path.basename(path),
        "z0_identity": {
            "n_pairs": reb.get("n_pairs"),
            "max_rel_p_diff_mu1": reb.get("max_rel_p_diff_mu1"),
            "max_rel_p_diff_mu2": reb.get("max_rel_p_diff_mu2"),
            "criterion_rel_p": reb.get("criterion_rel_p"),
            "pass_rel_p": reb.get("pass_rel_p"),
            "max_abs_mass_diff_gev": reb.get("max_abs_mass_diff_gev"),
            "criterion_mass_diff_gev": reb.get("criterion_mass_diff_gev"),
            "pass_mass_diff": reb.get("pass_mass_diff"),
            "n_entries_O": hist.get("n_entries_O"),
            "n_entries_Z0": hist.get("n_entries_Z0"),
            "n_differing_entries": hist.get("n_differing_entries"),
            "n_differing_bins_20cells": hist.get("n_differing_bins_20cells"),
            "merged_hist_identical": hist.get("merged_hist_identical"),
            "per_cell_hist_identical": hist.get("per_cell_hist_identical"),
            "n_entries_within_1e_6_of_edge": hist.get("n_entries_within_1e_6_of_edge"),
            "edge_grid_gev": hist.get("edge_grid_gev"),
            "near_edge_listed": len(hist.get("near_edge_entries") or []),
            "near_edge_listed_truncated": hist.get("near_edge_listed_truncated"),
            "pass": hist.get("pass"),
        },
        "kernel_identity": (idt.get("kernel_identity") or {}),
        "ladder": rows,
        "width_deviation_vs_O_pct": width_dev,
        "significant_steps": sig_steps,
        "s_scan_endpoints": {
            "Z2b": (scan.get("Z2b") or {}).get("endpoint_rel_sigma_pct"),
            "Z4": (scan.get("Z4") or {}).get("endpoint_rel_sigma_pct"),
            "Z2b_rel_mu": (scan.get("Z2b") or {}).get("endpoint_rel_mu_pct"),
            "Z4_rel_mu": (scan.get("Z4") or {}).get("endpoint_rel_mu_pct"),
            "Z2b_delta_over_scan": (scan.get("Z2b") or {}).get("delta_rel_sigma_pct_full_scan"),
            "Z4_delta_over_scan": (scan.get("Z4") or {}).get("delta_rel_sigma_pct_full_scan"),
        },
        "z4_s_pm_0p1": scan.get("Z4_s_pm_0p1"),
        "dth_vs_energy_split_at_s_minus_1": scan.get("dth_vs_energy_split_at_s_minus_1"),
        "old_kernel_variant": doc.get("old_kernel_variant"),
        "bootstrap": {
            "reduced": boot.get("reduced"),
            "n_reps": boot.get("n_reps"),
            "n_reps_requested": boot.get("n_reps_requested"),
            "seed": boot.get("seed"),
            "bin_gev": boot.get("bin_gev"),
            "wall_s": boot.get("wall_s"),
        },
        "stop_conditions": doc.get("stop_conditions"),
        "wall_s_recorded": doc.get("wall_s"),
        "status": doc.get("status"),
    }
    doc["closing_report"] = clean(report)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean(doc), fh, indent=1, allow_nan=False)
    print(json.dumps(report, indent=1)[:4000])


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        "verify", "T8a-r3", "Y4_ladder_z.json")
    main(p)
