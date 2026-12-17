#!/usr/bin/env python
"""T7b S14 exploratory analysis: what would section 5 select if C6 were not a criterion?

Not preregistered. Uses decision.py with a synthetic passing C6 for every record (so the C6
check no longer eliminates anything), keeps the real C1-C4 val metrics and the real C3
elimination rule, and keeps C5 from the cross-process C1-C3 runs (C4 unavailable).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "repo"
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim import decision as D  # noqa: E402

BASELINES = ("B0", "B0phi", "B0e", "B5")
CNF = ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8")
CFM = ("F1", "F2", "F3", "F4")
RECORDS = ("12354", "12355", "12356", "12357")

# Synthetic C6 used only to switch the C6 criterion off (values far above the thresholds).
C6_OFF = {"cpu_mu_per_s": 1.0e7, "gpu_mu_per_s": 1.0e9}


def _summ(path: Path, cut: str = "Bprime"):
    obj = json.loads(path.read_text(encoding="utf-8"))
    ev = obj["evaluations"][cut]["evaluation"]
    return {
        "C1_f3": ev["C1"]["summary"]["n_cells_exceed_f3"],
        "C1_f5": ev["C1"]["summary"]["n_cells_exceed_f5"],
        "C2_pass": ev["C2"]["summary"]["n_groups_pass"],
        "C3_exceed": ev["C3"]["summary"]["n_cells_exceed"],
        "C4_z_median": (ev.get("C4") or {}).get("summary", {}).get("z_median"),
    }


def build(name: str, family: str, val_dir: Path, crossproc_dir: Path, params=None):
    m = _summ(val_dir / f"{name}__val.json")
    c5 = {}
    for rec in RECORDS:
        p = crossproc_dir / f"{name}__{rec}.json"
        if not p.exists():
            c5[rec] = None
            continue
        c5[rec] = _summ(p)
    return {
        "name": name,
        "family": family,
        "params": params,
        "metrics": {
            "C1": {"n_cells": 40, "n_cells_exceed_f3": m["C1_f3"], "n_cells_exceed_f5": m["C1_f5"]},
            "C2": {"n_groups": 8, "n_groups_pass": m["C2_pass"]},
            "C3": {"n_cells": 40, "n_cells_exceed": m["C3_exceed"]},
            "C4": {"z_median": m["C4_z_median"]},
            "C5": c5 or None,
            "C6": dict(C6_OFF),
        },
        "eliminated": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval")
    ap.add_argument("--baseline-val-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval")
    ap.add_argument("--crossproc-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval_crossproc_c123")
    ap.add_argument("--baseline-crossproc-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S14_exploratory.json")
    args = ap.parse_args()

    val_dir = WS / args.val_dir
    crossproc_dir = WS / args.crossproc_dir

    records = []
    for nm in BASELINES:
        # baseline cross-process files in S6_eval are named B0__12354.json etc.
        records.append(build(nm, "baseline", val_dir, WS / args.baseline_crossproc_dir))
    for nm in CNF:
        records.append(build(nm, "cnf", val_dir, crossproc_dir))
    for nm in CFM:
        records.append(build(nm, "cfm", val_dir, crossproc_dir))

    best1 = D.best_baselines(records, layer=1)
    best2 = D.best_baselines(records, layer=2)

    cands = [r for r in records if r["family"] in ("cnf", "cfm")]
    b0 = next(r for r in records if r["name"] == "B0")
    layer1 = {r["name"]: D.first_layer(r, best1, b0_record=b0) for r in cands}
    ranking = {}
    for fam in ("cnf", "cfm"):
        ranking[fam] = D.rank_family([r for r in cands if r["family"] == fam], best=best1, b0_record=b0)

    selection = D.select_k_sim(
        [r for r in cands if r["family"] == "cnf"],
        [r for r in cands if r["family"] == "cfm"],
        baselines=records,
        best=best1,
        b0_record=b0,
    )

    out = {
        "schema": "t7b_s14_exploratory/v1",
        "task": "T7b S14 non-preregistered exploratory analysis (C6 switched off)",
        "note": "C6 is replaced by a synthetic passing value for every record; real C1-C4 val metrics and the real C3 elimination are kept. C5 uses the cross-process C1-C3 runs (C4 unavailable).",
        "best_baselines": {"layer1": best1, "layer2": best2},
        "layer1": {k: {kk: vv for kk, vv in v.items() if kk != "record"} for k, v in layer1.items()},
        "ranking": {k: [{kk: vv for kk, vv in row.items() if kk != "record"} if isinstance(row, dict) else row for row in v] for k, v in ranking.items()},
        "selection": selection,
        "records": [{"name": r["name"], "family": r["family"], "C1_f3": r["metrics"]["C1"]["n_cells_exceed_f3"], "C1_f5": r["metrics"]["C1"]["n_cells_exceed_f5"], "C2": r["metrics"]["C2"]["n_groups_pass"], "C3": r["metrics"]["C3"]["n_cells_exceed"], "C4_z_median": r["metrics"]["C4"]["z_median"], "C5": r["metrics"]["C5"]} for r in records],
    }
    out["selection"] = {k: v for k, v in selection.items()}
    p = WS / args.out
    p.write_text(json.dumps(out, indent=2, sort_keys=False, default=str), encoding="utf-8")
    print(json.dumps({"out": str(p), "k_sim": selection.get("k_sim"), "delivery": selection.get("delivery"), "eliminated": selection.get("families_fully_eliminated")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())