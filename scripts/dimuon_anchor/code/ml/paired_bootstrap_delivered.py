"""R2: paired bootstrap of network vs family under both width estimators.

Inputs are existing per-cell tables (no retraining):
  results/ml/baseline_benchmark.json           family soft-core and delivered network rows
  results/ml/family_hist_benchmark.json        family histogram-width rows
  results/ml/same_estimator_rerun.json         network soft-core widths per cell
  results/ml/v26_meanlim/hist_validation.json  delivered data widths per cell

Protocol: 20 common out-of-sample cells, 20,000 cell resamples, seed 20261031,
delta = network - family; negative favours the network. For each arm and each
statistic the bootstrap generator is seeded fresh, so the two statistics are
independent replications of the same protocol.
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
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json"
NB = 20000
SEED = 20261031
TOL = 0.10
REGIONS = ("psi2s", "ups1s")


def summarize(values, higher_is_better):
    rng = np.random.default_rng(SEED)
    n = values.size
    boots = np.array([rng.choice(values, size=n, replace=True).mean() for _ in range(NB)])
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

    arms = {}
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
                ratio = float(srows[k]["sigma_sim_soft_MeV"]) / float(hrows[k]["sigma_data_MeV"])
                ab = abs(float(np.log(ratio)))
                npass = bool(abs(ratio - 1.0) <= TOL)
            cells.append({
                "region": k[0], "ieta": k[1], "ipt": k[2],
                "family_abs_log": float(f["abs_log_ratio"]),
                "network_abs_log": ab,
                "family_pass": bool(f["pass"]), "network_pass": npass,
                "delta_pass": int(npass) - int(bool(f["pass"])),
                "delta_log_sq": ab ** 2 - float(f["abs_log_ratio"]) ** 2,
            })
        dpass = np.array([c["delta_pass"] for c in cells], float)
        dmsle = np.array([c["delta_log_sq"] for c in cells], float)
        pn = sum(c["network_pass"] for c in cells)
        pf = sum(c["family_pass"] for c in cells)
        both = sum(c["network_pass"] and not c["family_pass"] for c in cells)
        fonly = sum(c["family_pass"] and not c["network_pass"] for c in cells)
        arms[arm] = {
            "n_cells": len(cells),
            "family_pass": pf, "network_pass": pn,
            "delta_pass": summarize(dpass, higher_is_better=True),
            "delta_mean_log_sq": summarize(dmsle, higher_is_better=False),
            "discordant": {"network_only": both, "family_only": fonly},
            "cells": cells,
        }
    rep = {
        "method": "paired bootstrap over the 20 common out-of-sample cells; resample cells with replacement",
        "n_boot": NB, "seed": SEED, "tolerance": TOL,
        "delta_definition": "network minus family; negative favours the network",
        "bootstrap_statistic": "median of the bootstrap distribution, with the 2.5-97.5 percentile interval",
        "estimators": {
            "delivered_hist": "network delivered histogram fit vs family histogram-width row, both against the same data fit",
            "soft_core": "network soft-core width vs family soft-core row; data side is the histogram fit in both",
        },
        "inputs": [str(p.relative_to(ROOT)) for p in (BENCH, FAMH, SOFT, HIST)],
        "arms": arms,
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for name, a in arms.items():
        print(name, "passes", a["family_pass"], a["network_pass"])
        print("  pass", json.dumps(a["delta_pass"]))
        print("  msle", json.dumps(a["delta_mean_log_sq"]))
        print("  discordant", a["discordant"])


if __name__ == "__main__":
    main()
