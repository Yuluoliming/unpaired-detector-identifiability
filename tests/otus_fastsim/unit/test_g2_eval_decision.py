# -*- coding: utf-8 -*-
"""Wiring tests for the g2_eval decision subcommand (T7b S5).

The PREREG_G2 v1.1 section 5/6 rules themselves live in
otus_fastsim.decision and are covered by tests/unit/test_decision.py.
These tests cover only the harness side: assembling one record per model from
eval JSONs (val -> C1-C4, cross-process -> C5), the C6 speed input, the family
map, the seed-verdict input, and the layer-1/layer-2 call chain.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\tools") / "g2_eval.py"
CUT = "Bprime"


@pytest.fixture(scope="module")
def g2():
    spec = importlib.util.spec_from_file_location("t7b_g2_eval_under_test", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _eval_doc(
    name: str,
    *,
    split: str = "val",
    kind: str | None = None,
    record: str | None = None,
    c1: tuple[int, int] = (0, 0),
    c2_pass: int = 8,
    c3: int = 0,
    c4_median: float = 0.0,
    c4_max: float = 2.0,
    c6: dict | None = None,
    n_params: int = 1000,
) -> dict:
    return {
        "schema": "g2_eval/v1",
        "task": "T7b g2_eval (PREREG_G2 v1.1 sections 2/4.1/4.2/5/6)",
        "subcommand": "eval",
        "model": {"name": name, "metadata": {"n_params": n_params}},
        "dataset": {
            "name": "sim12353_muons_v1" if split == "val" else "sim1235x_muons_full_v1",
            "kind": kind or ("single_process" if split == "val" else "crossproc"),
            "record": record,
            "split": split,
            "n_rows_after_split": 1000,
        },
        "evaluations": {
            CUT: {
                "cut": CUT,
                "n_a": 500,
                "n_b": 500,
                "evaluation": {
                    "C1": {
                        "summary": {
                            "n_cells": 40,
                            "n_cells_exceed_f3": c1[0],
                            "n_cells_exceed_f5": c1[1],
                        }
                    },
                    "C2": {"summary": {"n_groups": 8, "n_groups_pass": c2_pass}},
                    "C3": {"summary": {"n_cells": 40, "n_cells_exceed": c3}},
                    "C4": {
                        "summary": {
                            "z_median": c4_median,
                            "z_max": c4_max,
                            "z_max_abs": abs(c4_max),
                        }
                    },
                },
            }
        },
        "C6": c6,
    }


def _write(tmp_path: Path, name: str, doc: dict) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _baselines(tmp_path: Path, *, with_crossproc: bool = True) -> list[Path]:
    """Four PREREG baselines on val, optionally with the four cross-process records."""
    spec = {
        "B0": {"c1": (24, 17), "c2_pass": 0, "c3": 1, "c4_median": 0.69, "c4_max": 9.85, "n_params": 1740},
        "B0phi": {"c1": (24, 17), "c2_pass": 3, "c3": 0, "c4_median": 0.74, "c4_max": 9.70, "n_params": 2320},
        "B0e": {"c1": (2, 1), "c2_pass": 0, "c3": 0, "c4_median": -0.36, "c4_max": 8.02, "n_params": 870870},
        "B5": {"c1": (2, 1), "c2_pass": 0, "c3": 0, "c4_median": -0.36, "c4_max": 8.02, "n_params": 34563},
    }
    paths = []
    for name, values in spec.items():
        paths.append(
            _write(
                tmp_path,
                f"{name}__val",
                _eval_doc(name, c6={"cpu_mu_per_s": 6.0e6, "gpu_mu_per_s": 2.0e8}, **values),
            )
        )
    if with_crossproc:
        cross = {
            "B0": {"c1": (21, 18), "c2_pass": 0, "c3": 1, "c4_median": 1.05},
            "B0phi": {"c1": (21, 18), "c2_pass": 3, "c3": 1, "c4_median": 1.03},
            "B0e": {"c1": (12, 16), "c2_pass": 0, "c3": 2, "c4_median": 1.705},
            "B5": {"c1": (12, 16), "c2_pass": 0, "c3": 2, "c4_median": 1.705},
        }
        for record in ("12354", "12355", "12356", "12357"):
            for name, values in cross.items():
                paths.append(
                    _write(
                        tmp_path,
                        f"{name}__{record}",
                        _eval_doc(name, split="crossproc", record=record, **values),
                    )
                )
    return paths


def _candidate(name: str, **overrides) -> dict:
    base = dict(c1=(0, 0), c2_pass=8, c3=0, c4_median=-0.5, c4_max=1.5, n_params=172308)
    base.update(overrides)
    c6 = base.pop("c6", {"cpu_mu_per_s": 5.0e5, "gpu_mu_per_s": 1.0e7})
    return _eval_doc(name, c6=c6, **base)


def _record_doc(name: str, record: str, **overrides) -> dict:
    base = dict(c1=(4, 4), c2_pass=3, c3=1, c4_median=1.0)
    base.update(overrides)
    return _eval_doc(name, split="crossproc", record=record, **base)


def _run(
    g2,
    tmp_path: Path,
    inputs: list[Path],
    *,
    speed: Path | None = None,
    family_map: Path | None = None,
    seed_verdicts: Path | None = None,
    baseline: str = "B0",
    out_name: str = "decision_out",
) -> dict:
    out = tmp_path / f"{out_name}.json"
    args = argparse.Namespace(
        inputs=[str(path) for path in inputs],
        out=str(out),
        root=str(tmp_path),
        cut=CUT,
        speed=[str(speed)] if speed else [],
        family_map=str(family_map) if family_map else None,
        seed_verdicts=str(seed_verdicts) if seed_verdicts else None,
        baseline=baseline,
        first_layer=None,
    )
    assert g2.cmd_decision(args) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_best_baselines_are_chosen_per_metric(g2, tmp_path):
    inputs = _baselines(tmp_path, with_crossproc=False)
    out = _run(g2, tmp_path, inputs)

    layer1 = out["best_baselines"]["layer1"]["names"]
    assert layer1 == {
        "C1_f3": "B0e",
        "C1_f5": "B0e",
        "C2": "B0phi",
        "C3": "B0phi",  # tie B0phi/B0e at 0 -> tie-break order
        "C4": "B0e",
    }
    # layer 2 adds B5 but the same per-metric winners survive here
    assert out["best_baselines"]["layer2"]["pool"] == ["B0", "B0phi", "B0e", "B5"]
    assert out["k_sim"] is None
    assert out["second_layer"] is None
    assert any("no candidate model supplied" in note for note in out["notes"])
    assert out["schema"] == "g2_decision/v2"
    assert out["prereg"]["version"] == "v1.1"


def test_family_ranking_and_k_sim_selection(g2, tmp_path):
    inputs = _baselines(tmp_path)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1", c4_median=-0.8, c4_max=1.2, n_params=300000)))
    inputs.append(_write(tmp_path, "N2__val", _candidate("N2", c4_median=0.9, c4_max=4.0, n_params=200000)))
    inputs.append(_write(tmp_path, "F1__val", _candidate("F1", c1=(4, 4), c4_median=0.5, n_params=100000)))
    for name in ("N1", "N2", "F1"):
        for record in ("12354", "12355", "12356", "12357"):
            inputs.append(_write(tmp_path, f"{name}__{record}", _record_doc(name, record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1", "N2"], "cfm": ["F1"]})

    out = _run(g2, tmp_path, inputs, family_map=family_map)

    assert out["families"] == {"cnf": ["N1", "N2"], "cfm": ["F1"]}
    cnf = out["family_ranking"]["cnf"]
    assert [entry["name"] for entry in cnf] == ["N1", "N2"]
    assert [entry["rank"] for entry in cnf] == [1, 2]
    assert out["family_ranking"]["cfm"][0]["name"] == "F1"
    assert out["k_sim"] == "N1"
    assert out["candidates"]["N1"]["layer1"]["verdict"] == "pass"
    assert out["selection"]["other_family"] == "F1"


def test_candidate_failure_reports_fallback(g2, tmp_path):
    inputs = _baselines(tmp_path)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1", c1=(1, 1))))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})

    out = _run(g2, tmp_path, inputs, family_map=family_map)

    layer1 = out["candidates"]["N1"]["layer1"]
    assert layer1["verdict"] == "not_obvious"
    assert "C1" in layer1["failed_conditions"]
    # C1_f5: 1 against B0e's 1 -> budget 0.5 -> fail
    assert layer1["checks"]["C1_f5"]["threshold"] == pytest.approx(0.5)
    assert layer1["checks"]["C1_f5"]["pass"] is False
    assert layer1["fallback"]["name"] == "B0e"
    assert out["second_layer"]["skipped"] is True
    assert out["second_layer"]["verdict"] == "not_obvious"


def test_layer2_needs_seed_verdicts(g2, tmp_path):
    inputs = _baselines(tmp_path)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1")))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})

    out = _run(g2, tmp_path, inputs, family_map=family_map)

    assert out["candidates"]["N1"]["layer1"]["verdict"] == "pass"
    assert out["second_layer"]["verdict"] == "not_evaluated"
    assert out["second_layer"]["skipped"] is True
    assert any("--seed-verdicts" in note for note in out["notes"])


def test_layer2_with_stable_seed_verdicts(g2, tmp_path):
    inputs = _baselines(tmp_path)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1")))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})
    seeds = _write(
        tmp_path,
        "seeds",
        {"N1": {20261106: "pass", 20261107: "pass", 20261108: "pass"}},
    )

    out = _run(g2, tmp_path, inputs, family_map=family_map, seed_verdicts=seeds)

    second = out["second_layer"]
    assert second["verdict"] == "sota"
    # C6 dominance over baselines is off: baseline C6 was stripped for the comparison
    assert all(
        entry["metrics"]["C6"]["status"] == "skipped"
        for entry in second["relative"]["comparisons"].values()
    )
    assert second["seeds"]["stable"] is True


def test_layer2_with_incomplete_seed_verdicts_is_unstable(g2, tmp_path):
    inputs = _baselines(tmp_path)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1")))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})
    seeds = _write(tmp_path, "seeds", {"N1": {20261106: "pass", 20261107: "pass"}})

    out = _run(g2, tmp_path, inputs, family_map=family_map, seed_verdicts=seeds)

    assert out["second_layer"]["verdict"] == "unstable"
    assert out["second_layer"]["seeds"]["complete"] is False


def test_speed_input_overrides_eval_c6(g2, tmp_path):
    inputs = _baselines(tmp_path, with_crossproc=False)
    slow = _candidate("N1", c6={"cpu_mu_per_s": 1.0e3, "gpu_mu_per_s": 1.0e3})
    inputs.append(_write(tmp_path, "N1__val", slow))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})
    speed = _write(tmp_path, "speed", {"models": {"N1": {"cpu_mu_per_s": 5.0e5, "gpu_mu_per_s": 1.0e7}}})

    out = _run(g2, tmp_path, inputs, family_map=family_map, speed=speed)

    assert out["metrics"]["N1"]["C6"]["source"].endswith("speed.json")
    assert out["candidates"]["N1"]["layer1"]["checks"]["C6"]["pass"] is True


def test_missing_speed_fails_c6(g2, tmp_path):
    inputs = _baselines(tmp_path, with_crossproc=False)
    inputs.append(_write(tmp_path, "N1__val", _candidate("N1", c6=None)))
    for record in ("12354", "12355", "12356", "12357"):
        inputs.append(_write(tmp_path, f"N1__{record}", _record_doc("N1", record)))
    family_map = _write(tmp_path, "families", {"cnf": ["N1"], "cfm": []})

    out = _run(g2, tmp_path, inputs, family_map=family_map)

    assert out["candidates"]["N1"]["layer1"]["checks"]["C6"]["pass"] is False
    assert out["candidates"]["N1"]["layer1"]["verdict"] == "unusable"


def test_legacy_baseline_is_reported_as_ignored(g2, tmp_path):
    inputs = _baselines(tmp_path, with_crossproc=False)
    out = _run(g2, tmp_path, inputs, baseline="B0phi")
    assert any("legacy --baseline 'B0phi' ignored" in note for note in out["notes"])


def test_unknown_family_and_missing_val_are_problems(g2, tmp_path):
    inputs = _baselines(tmp_path, with_crossproc=False)
    inputs.append(_write(tmp_path, "X1__val", _candidate("X1")))
    family_map = _write(tmp_path, "families", {"cnf": [], "cfm": []})

    out = _run(g2, tmp_path, inputs, family_map=family_map)

    reasons = [problem["reason"] for problem in out["problems"]]
    assert any("no family in --family-map" in reason for reason in reasons)
    assert out["families"] == {"cnf": [], "cfm": []}
    assert out["k_sim"] is None
