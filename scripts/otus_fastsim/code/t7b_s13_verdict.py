#!/usr/bin/env python
"""T7b S13: recompute the two-layer verdict on the test numbers alone.

PREREG_G2 v1.2 section 7: after the val decision freezes K_sim, the per-layer
best baselines and the first configuration of the other family, each of them is
evaluated exactly once on test.  The verdict is then recomputed with the same
frozen decision module, using the test C1-C4 numbers, the val cross-process C5
records (test is never re-read for C5) and the measured C6 speeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
sys.path.insert(0, str(REPO / "src"))

import otus_fastsim.decision as D  # noqa: E402

BASELINES = ("B0", "B0phi", "B0e", "B5")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(path: Path) -> dict:
    obj = _load(path)
    cut = next(iter(obj["evaluations"]))
    ev = obj["evaluations"][cut]
    metrics = ev.get("evaluation") or {}
    out = {}
    for key in ("C1", "C2", "C3", "C4"):
        block = metrics.get(key) or {}
        out[key] = block.get("summary")
    return {"cut": cut, "n_rows": ev.get("n_rows"), "n_a": ev.get("n_a"), "n_b": ev.get("n_b"),
            "metrics": out, "path": str(path.relative_to(ROOT)).replace("\\", "/")}


def _crossproc_record(path: Path) -> dict:
    obj = _load(path)
    cut = next(iter(obj["evaluations"]))
    ev = obj["evaluations"][cut]
    metrics = ev.get("evaluation") or {}
    c1 = (metrics.get("C1") or {}).get("summary") or {}
    c2 = (metrics.get("C2") or {}).get("summary") or {}
    c3 = (metrics.get("C3") or {}).get("summary") or {}
    c4 = (metrics.get("C4") or {}).get("summary") or {}
    return {
        "C1_f3": c1.get("n_cells_exceed_f3"),
        "C1_f5": c1.get("n_cells_exceed_f5"),
        "C2_pass": c2.get("n_groups_pass"),
        "C3_exceed": c3.get("n_cells_exceed"),
        "C4_z_median": c4.get("z_median"),
        "n_rows": ev.get("n_rows"),
    }


def _record(name: str, test: dict | None, c5: dict, speed: dict | None,
            family: str | None, n_params: int | None) -> dict:
    metrics = {
        "C1": {"n_cells": (test or {}).get("metrics", {}).get("C1", {}).get("n_cells", 40) if test else None,
               "n_cells_exceed_f3": (test or {}).get("metrics", {}).get("C1", {}).get("n_cells_exceed_f3") if test else None,
               "n_cells_exceed_f5": (test or {}).get("metrics", {}).get("C1", {}).get("n_cells_exceed_f5") if test else None},
        "C2": {"n_groups": (test or {}).get("metrics", {}).get("C2", {}).get("n_groups", 8) if test else None,
               "n_groups_pass": (test or {}).get("metrics", {}).get("C2", {}).get("n_groups_pass") if test else None},
        "C3": {"n_cells": (test or {}).get("metrics", {}).get("C3", {}).get("n_cells", 40) if test else None,
               "n_cells_exceed": (test or {}).get("metrics", {}).get("C3", {}).get("n_cells_exceed") if test else None},
        "C4": {"z_median": (test or {}).get("metrics", {}).get("C4", {}).get("z_median") if test else None,
               "z_max": (test or {}).get("metrics", {}).get("C4", {}).get("z_max") if test else None,
               "z_max_abs": (test or {}).get("metrics", {}).get("C4", {}).get("z_max_abs") if test else None},
        "C5": c5 or None,
        "C6": speed,
    }
    return {"name": name, "family": family, "params": n_params, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s13", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S13_test_confirmation.json")
    parser.add_argument("--s11-decision", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_decision/pass2.json")
    parser.add_argument("--crossproc-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval_crossproc")
    parser.add_argument("--s12", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S12_seed_stability.json")
    parser.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S13_verdict.json")
    args = parser.parse_args(argv)

    s13 = _load((ROOT / args.s13).resolve())
    s11 = _load((ROOT / args.s11_decision).resolve())
    s12_path = (ROOT / args.s12).resolve()
    s12 = _load(s12_path) if s12_path.is_file() else {"seeds": {}}
    cross_dir = (ROOT / args.crossproc_dir).resolve()

    frozen = (s13.get("frozen") or {}).get("content") or {}
    k_sim = frozen.get("k_sim")
    other = frozen.get("other_family")
    entities = list(s13.get("entities") or [])
    speeds = ((s11.get("best_baselines") or {}) and None) or None  # not used; speed map below
    speed_path = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S11_decision" / "speed_for_decision.json")
    speed_map = (_load(speed_path).get("models") or {}) if speed_path.is_file() else {}
    fam_map = _load((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S11_family_map.json")).get("families") or {}
    family_of = {name: fam for fam, names in fam_map.items() for name in names}

    test_summaries: dict[str, dict | None] = {}
    for item in s13.get("results") or []:
        name = item.get("model")
        path = (ROOT / item["summary"]["path"]).resolve() if item.get("summary") else None
        test_summaries[name] = _summary(path) if path else None

    val_records = {rec.get("name"): rec for rec in (s11.get("records") or [])} if isinstance(s11.get("records"), list) else {}
    c5: dict[str, dict] = {}
    for name in (k_sim, other):
        if not name:
            continue
        c5[name] = {}
        for dataset in ("12354", "12355", "12356", "12357"):
            path = cross_dir / f"{name}__{dataset}.json"
            if path.is_file():
                c5[name][dataset] = _crossproc_record(path)

    records = []
    for name in BASELINES:
        if name in test_summaries:
            records.append(_record(name, test_summaries.get(name), {}, speed_map.get(name), None, None))
    for name in (k_sim, other):
        if name and name in test_summaries:
            records.append(_record(name, test_summaries.get(name), c5.get(name) or {},
                                   speed_map.get(name), family_of.get(name), None))

    b0_record = next((rec for rec in records if rec.get("name") == "B0"), None)
    best1 = D.best_baselines(records, layer=1)
    best2 = D.best_baselines(records, layer=2, extra_names=[other] if other else ())

    k_record = next((rec for rec in records if rec.get("name") == k_sim), None)
    if k_record is None:
        delivery = ((((s11.get("selection") or {}).get("delivery")) or {}) if isinstance(s11.get("selection"), dict) else {})
        payload = {
            "schema": "t7b_s13_verdict/v1",
            "task": "T7b S13: test-split verdict (PREREG_G2 v1.2 sections 6/7)",
            "frozen": frozen,
            "k_sim": k_sim,
            "entities_with_test_numbers": sorted(test_summaries),
            "test_summaries": test_summaries,
            "records": records,
            "best_baselines": {"layer1": best1, "layer2": best2},
            "layer1": {"verdict": "unusable", "computed_on": "val", "reason": "PREREG_G2 v1.2 section 5.6: both neural families were eliminated on val, so the first layer is unusable; no candidate exists to re-judge on test"},
            "layer2": {"verdict": "not_evaluated", "reason": "PREREG_G2 v1.2 section 6.2 requires a first-layer pass and a frozen K_sim; neither exists"},
            "delivery": delivery or None,
            "reason": "no K_sim was frozen: PREREG_G2 v1.2 section 5.6 eliminated both neural families on val (C6, and C3 for CFM); the first layer is 'unusable' and the best baseline is delivered",
            "val_layer1_verdict": (((s11.get("candidates") or {}).get(k_sim) or {}).get("layer1")) if k_sim else None,
            "seed_verdicts": {},
            "notes": [
                "Test numbers are reported for the frozen best baselines only; no K_sim exists, so no first/second layer verdict is recomputed.",
                "C1-C4 come from the single test evaluation; C6 is the measured steady-state throughput.",
            ],
        }
        out = (ROOT / args.out).resolve()
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"k_sim": None, "delivery": (delivery or {}).get("name"),
                          "entities": sorted(test_summaries), "out": str(out)}, indent=2, ensure_ascii=False))
        return 0
    layer1 = D.first_layer(k_record, best1, b0_record=b0_record)

    seed_verdicts = {}
    block = (s12.get("seeds") or {})
    if k_sim in block:
        seed_verdicts = block[k_sim]
    elif isinstance(block, dict) and all(isinstance(v, str) for v in block.values()):
        seed_verdicts = block

    layer2 = None
    if layer1["verdict"] == D.VERDICT_PASS:
        baselines = [rec for rec in records if rec.get("name") != k_sim]
        layer2 = D.second_layer(k_record, baselines, seed_verdicts=seed_verdicts,
                                best=best2, first_layer_verdict=layer1["verdict"],
                                enforce_c6_dominance=False)

    val_layer1 = (((s11.get("candidates") or {}).get(k_sim) or {}).get("layer1"))
    payload = {
        "schema": "t7b_s13_verdict/v1",
        "task": "T7b S13: test-split verdict (PREREG_G2 v1.2 sections 6/7)",
        "frozen": frozen,
        "entities_with_test_numbers": sorted(test_summaries),
        "test_summaries": test_summaries,
        "records": records,
        "best_baselines": {"layer1": best1, "layer2": best2},
        "layer1": layer1,
        "layer2": layer2,
        "val_layer1_verdict": val_layer1,
        "val_layer2_verdict": (((s11.get("second_layer") or {}).get(k_sim)) or {}).get("verdict")
        if isinstance(s11.get("second_layer"), dict) else None,
        "seed_verdicts": seed_verdicts,
        "c5_sources": {name: sorted((c5.get(name) or {}).keys()) for name in (k_sim, other) if name},
        "notes": [
            "C1-C4 come from the single test evaluation; C5 comes from the val cross-process runs (test is not re-read); C6 is the measured steady-state throughput.",
            "enforce_c6_dominance=False follows PREREG_G2 v1.2 section 6.2: C6 is only an absolute threshold.",
        ],
    }
    out = (ROOT / args.out).resolve()
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"k_sim": k_sim, "layer1": layer1["verdict"],
                      "layer2": (layer2 or {}).get("verdict"),
                      "best_layer1": best1.get("names"), "out": str(out)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
