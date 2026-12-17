"""Verify the paired bootstrap is the source of Table I and rebuild if needed.

The archived bootstrap consumes the same per-cell values as Table I.  This
script makes that explicit, recomputes the two point estimates and the
same-seed bootstrap, and writes results/ml/paired_bootstrap_table1.json.
No nTuple is read.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"
FAMH = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json"
SOFT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json"
HIST = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"
ARCH = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json"
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json"
NB = 20000
SEED = 20261031
TOL = 0.10
REGIONS = ("psi2s", "ups1s")


def summarize(values, higher_is_better):
    rng = np.random.default_rng(SEED)
    n = values.size
    boots = np.array([rng.choice(values, size=n, replace=True).mean()
                      for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better = boots > 0 if higher_is_better else boots < 0
    return {
        "sample_mean": float(values.mean()),
        "bootstrap_median": float(np.median(boots)),
        "ci95": [float(lo), float(hi)],
        "fraction_network_better": float(np.mean(better)),
    }


def main():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    famh = json.loads(FAMH.read_text(encoding="utf-8"))
    soft = json.loads(SOFT.read_text(encoding="utf-8"))
    hist = json.loads(HIST.read_text(encoding="utf-8"))
    arch = json.loads(ARCH.read_text(encoding="utf-8"))

    fam_soft = {(r, x["ieta"], x["ipt"]): x for r in REGIONS
                for x in bench["cells"]["roch-full"][r]}
    fam_hist = {(r, x["ieta"], x["ipt"]): x for r in REGIONS
                for x in famh["regions"][r]}
    net_hist = {(r, x["ieta"], x["ipt"]): x for r in REGIONS
                for x in bench["cells"]["neural"][r]}
    hrows = {(r, x["ieta"], x["ipt"]): x for r, blk in hist["regions"].items()
             for x in blk.get("rows", [])}
    srows = {(x["region"], x["ieta"], x["ipt"]): x for x in soft["rows"]}
    keys = sorted(fam_soft)
    assert len(keys) == 20

    cells_by_arm = {}
    for arm in ("delivered_hist", "soft_core"):
        cells = []
        for k in keys:
            if arm == "delivered_hist":
                f = fam_hist[k]
                n = net_hist[k]
                ab = float(n["abs_log_ratio"])
                npass = bool(n["pass"])
            else:
                f = fam_soft[k]
                ratio = (float(srows[k]["sigma_sim_soft_MeV"])
                         / float(hrows[k]["sigma_data_MeV"]))
                ab = abs(float(np.log(ratio)))
                npass = bool(abs(ratio - 1.0) <= TOL)
            cells.append({
                "region": k[0], "ieta": k[1], "ipt": k[2],
                "family_abs_log": float(f["abs_log_ratio"]),
                "network_abs_log": ab,
                "family_pass": bool(f["pass"]),
                "network_pass": npass,
                "delta_pass": int(npass) - int(bool(f["pass"])),
                "delta_log_sq": ab ** 2 - float(f["abs_log_ratio"]) ** 2,
            })
        cells_by_arm[arm] = cells

    arch_cells = {}
    for arm in ("delivered_hist", "soft_core"):
        arch_cells[arm] = {(c["region"], c["ieta"], c["ipt"]): c
                           for c in arch["arms"][arm]["cells"]}

    checks = {}
    for arm in ("delivered_hist", "soft_core"):
        max_fam = 0.0
        max_net = 0.0
        max_dls = 0.0
        for c in cells_by_arm[arm]:
            k = (c["region"], c["ieta"], c["ipt"])
            a = arch_cells[arm][k]
            max_fam = max(max_fam, abs(c["family_abs_log"] - a["family_abs_log"]))
            max_net = max(max_net, abs(c["network_abs_log"] - a["network_abs_log"]))
            max_dls = max(max_dls, abs(c["delta_log_sq"] - a["delta_log_sq"]))
        checks[arm] = {
            "n_cells": len(cells_by_arm[arm]),
            "max_abs_delta_family_abs_log": max_fam,
            "max_abs_delta_network_abs_log": max_net,
            "max_abs_delta_delta_log_sq": max_dls,
            "same_per_cell_values_as_archived_bootstrap": bool(
                max_fam < 1e-12 and max_net < 1e-12 and max_dls < 1e-12),
        }

    table1 = {}
    for arm in ("delivered_hist", "soft_core"):
        cells = cells_by_arm[arm]
        dpass = np.array([c["delta_pass"] for c in cells], float)
        dmsle = np.array([c["delta_log_sq"] for c in cells], float)
        npass = sum(c["network_pass"] for c in cells)
        fpass = sum(c["family_pass"] for c in cells)
        fam_ab = np.array([c["family_abs_log"] for c in cells], float)
        net_ab = np.array([c["network_abs_log"] for c in cells], float)
        table1[arm] = {
            "n_cells": len(cells),
            "family_pass": fpass,
            "network_pass": npass,
            "family_median_abs_log": float(np.median(fam_ab)),
            "network_median_abs_log": float(np.median(net_ab)),
            "family_mean_log_sq": float(np.mean(fam_ab ** 2)),
            "network_mean_log_sq": float(np.mean(net_ab ** 2)),
            "delta_pass_point": float(dpass.mean()),
            "delta_mean_log_sq_point": float(dmsle.mean()),
            "delta_pass_bootstrap": summarize(dpass, higher_is_better=True),
            "delta_mean_log_sq_bootstrap": summarize(dmsle, higher_is_better=False),
            "discordant": {
                "network_only": int(sum(c["network_pass"] and not c["family_pass"]
                                        for c in cells)),
                "family_only": int(sum(c["family_pass"] and not c["network_pass"]
                                       for c in cells)),
            },
        }

    # Cross-check the reconstructed aggregate against the stored Table I rows.
    bt = soft["benchmark_table"]
    table1_checks = {
        "family_soft": {
            "stored": bt["family"]["out_of_sample"],
            "rebuilt": {k: table1["soft_core"][k] for k in
                        ("n_cells", "family_pass", "family_median_abs_log",
                         "family_mean_log_sq")},
        },
        "network_soft": {
            "stored": bt["network_soft"]["out_of_sample"],
            "rebuilt": {k: table1["soft_core"][k] for k in
                        ("n_cells", "network_pass", "network_median_abs_log",
                         "network_mean_log_sq")},
        },
        "network_hist": {
            "stored": bt["network_old"]["out_of_sample"],
            "rebuilt": {k: table1["delivered_hist"][k] for k in
                        ("n_cells", "network_pass", "network_median_abs_log",
                         "network_mean_log_sq")},
        },
    }
    # family histogram aggregate is in family_hist_benchmark's own summary
    famh_summary = famh.get("summary") or famh.get("benchmark_table")
    table1_checks["family_hist_stored_raw"] = famh_summary

    rep = {
        "method": "paired bootstrap over the 20 common out-of-sample cells; "
                  "same per-cell values as Table I",
        "n_boot": NB,
        "seed": SEED,
        "tolerance": TOL,
        "delta_definition": "network minus family; negative favours the network",
        "same_source": all(v["same_per_cell_values_as_archived_bootstrap"]
                           for v in checks.values()),
        "per_cell_source_checks": checks,
        "table1": table1,
        "table1_checks": table1_checks,
        "paper_claims": {
            "line_458_paired_mean_diff": {
                "paper_value": -0.00038,
                "paper_kind": "bootstrap median",
                "point_estimate": table1["soft_core"]["delta_mean_log_sq_point"],
                "suggested_replacement": "-0.00057",
                "ci95": table1["soft_core"]["delta_mean_log_sq_bootstrap"]["ci95"],
            },
            "line_467_delivered_mean_diff": {
                "paper_value": 0.106,
                "paper_kind": "bootstrap median",
                "point_estimate": table1["delivered_hist"]["delta_mean_log_sq_point"],
                "suggested_replacement": "+0.1095",
                "ci95": table1["delivered_hist"]["delta_mean_log_sq_bootstrap"]["ci95"],
            },
            "line_466_paired_pass_diff": {
                "paper_value": -0.20,
                "rows": "network histogram row (11/20) minus family histogram row (15/20)",
                "point_estimate": table1["delivered_hist"]["delta_pass_point"],
                "status": "already the point estimate; paper should name the two rows",
            },
        },
        "suggested_sentence_pass_diff": (
            "The paired pass difference between the network histogram row "
            "(11/20) and the family histogram row (15/20) is $-0.20$ with "
            "interval $[-0.50,+0.10]$."),
    }
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep["per_cell_source_checks"], indent=1))
    print("same_source", rep["same_source"])
    for arm in ("soft_core", "delivered_hist"):
        print(arm, json.dumps(table1[arm], indent=1))


if __name__ == "__main__":
    main()
