# -*- coding: utf-8 -*-
"""PREREG_G2 v1.1 第 5/6 节判定逻辑的单元测试（otus_fastsim.decision）。

测试只构造人工指标，不依赖 data 标记的数据集；与 CI 的
python -m pytest -q -m "not data" tests/unit 兼容。
"""

from __future__ import annotations

import pytest

from otus_fastsim import decision
from otus_fastsim.decision import (
    SEEDS,
    best_baselines,
    c1_budget,
    c1_pass,
    c6_pass,
    first_layer,
    rank_family,
    second_layer,
    seed_stability,
    select_k_sim,
)

C5_RECORDS = ("12354", "12355", "12356", "12357")
FAST = {"cpu_mu_per_s": 2.0e6, "gpu_mu_per_s": 2.0e7}
SLOW_CPU = {"cpu_mu_per_s": 2.0e4, "gpu_mu_per_s": 2.0e7}
LOW_GPU = {"cpu_mu_per_s": 2.0e6, "gpu_mu_per_s": 5.0e5}

_UNSET = object()


def rec(
    name,
    *,
    family="cnf",
    params=None,
    f3=0,
    f5=0,
    c2=8,
    n_groups=8,
    c3=0,
    z_median=0.5,
    z_max=2.0,
    z_max_abs=_UNSET,
    c5=_UNSET,
    c6=_UNSET,
    eliminated=False,
):
    """构造一个符合接线层约定的 record。"""
    if z_max_abs is _UNSET:
        z_max_abs = abs(z_max)
    return {
        "name": name,
        "family": family,
        "params": params,
        "metrics": {
            "C1": {"n_cells": 40, "n_cells_exceed_f3": f3, "n_cells_exceed_f5": f5},
            "C2": {"n_groups": n_groups, "n_groups_pass": c2},
            "C3": {"n_cells": 40, "n_cells_exceed": c3},
            "C4": {"z_median": z_median, "z_max": z_max, "z_max_abs": z_max_abs},
            "C5": None if c5 is _UNSET else c5,
            "C6": FAST if c6 is _UNSET else c6,
        },
        "eliminated": eliminated,
    }


def c5_block(*, f3=3, f5=2, c2=7, c3=1, z=1.2, records=C5_RECORDS):
    return {
        record: {
            "C1_f3": f3,
            "C1_f5": f5,
            "C2_pass": c2,
            "C3_exceed": c3,
            "C4_z_median": z,
        }
        for record in records
    }


def layer1_pool():
    return [
        rec(
            "B0",
            family="baseline",
            f3=4,
            f5=3,
            c2=8,
            c3=0,
            z_median=0.8,
            c5=c5_block(f3=3, f5=2, c2=7, c3=1, z=1.2),
        ),
        rec(
            "B0phi",
            family="baseline",
            f3=6,
            f5=5,
            c2=7,
            c3=1,
            z_median=1.1,
            c5=c5_block(f3=4, f5=3, c2=6, c3=2, z=1.4),
        ),
        rec(
            "B0e",
            family="baseline",
            f3=3,
            f5=4,
            c2=8,
            c3=2,
            z_median=0.9,
            c5=c5_block(f3=3, f5=3, c2=7, c3=1, z=1.3),
        ),
    ]


def layer1_candidate(**over):
    payload = dict(
        name="K",
        f3=1,
        f5=1,
        c2=8,
        c3=0,
        z_median=0.4,
        c5=c5_block(f3=2, f5=1, c2=8, c3=0, z=1.0),
    )
    payload.update(over)
    return rec(**payload)


def second_pool():
    return [
        rec(
            "B0",
            family="baseline",
            f3=3,
            f5=2,
            c2=7,
            c3=1,
            z_median=1.2,
            z_max=4.0,
            c5=c5_block(f3=3, f5=2, c2=7, c3=1, z=1.2),
            c6={"cpu_mu_per_s": 1.0e6, "gpu_mu_per_s": 1.0e7},
        ),
        rec(
            "B0phi",
            family="baseline",
            f3=4,
            f5=3,
            c2=7,
            c3=2,
            z_median=1.4,
            z_max=4.5,
            c5=c5_block(f3=4, f5=3, c2=7, c3=2, z=1.4),
            c6={"cpu_mu_per_s": 1.1e6, "gpu_mu_per_s": 1.1e7},
        ),
        rec(
            "B0e",
            family="baseline",
            f3=2,
            f5=2,
            c2=6,
            c3=1,
            z_median=1.0,
            z_max=3.8,
            c5=c5_block(f3=3, f5=2, c2=6, c3=1, z=1.1),
            c6={"cpu_mu_per_s": 1.2e6, "gpu_mu_per_s": 1.2e7},
        ),
        rec(
            "B5",
            family="baseline",
            f3=1,
            f5=1,
            c2=8,
            c3=0,
            z_median=0.6,
            z_max=3.0,
            c5=c5_block(f3=2, f5=2, c2=8, c3=0, z=1.5),
            c6={"cpu_mu_per_s": 1.5e6, "gpu_mu_per_s": 1.5e7},
        ),
    ]


def second_candidate(**over):
    payload = dict(
        name="K",
        f3=1,
        f5=1,
        c2=8,
        c3=0,
        z_median=0.5,
        z_max=2.0,
        c5=c5_block(f3=1, f5=1, c2=8, c3=0, z=1.0),
        c6={"cpu_mu_per_s": 2.0e6, "gpu_mu_per_s": 2.0e7},
    )
    payload.update(over)
    return rec(**payload)


STABLE_SEEDS = {20261106: 1, 20261107: 1, 20261108: 1}


def run_second(candidate, baselines, **kwargs):
    """按 PREREG 6.2 前置条件（第一层已通过）调用第二层。"""
    kwargs.setdefault("first_layer_verdict", "pass")
    kwargs.setdefault("seed_verdicts", STABLE_SEEDS)
    return second_layer(candidate, baselines, **kwargs)


def rank_pool():
    return [
        rec("B0", family="baseline", f3=4, f5=4, c2=8, c3=0, z_median=1.0, c5=c5_block()),
        rec("B0phi", family="baseline", f3=5, f5=5, c2=8, c3=1, z_median=1.2, c5=c5_block()),
        rec("B0e", family="baseline", f3=6, f5=6, c2=8, c3=2, z_median=1.4, c5=c5_block()),
    ]


def rank_results(specs):
    pool = rank_pool()
    best = best_baselines(pool, layer=1)
    out = []
    for spec in specs:
        out.append(first_layer(rec(**spec), best, b0_record=pool[0]))
    return out


# --------------------------------------------------------------------------
# 阈值常量 / Interpretation
# --------------------------------------------------------------------------
def test_threshold_constants_match_prereg():
    assert decision.C1_RELATIVE_FRACTION == 0.5
    assert decision.C1_LAYER2_MAX_EXCEED == 4
    assert decision.C2_LAYER1_MIN_PASS == 6
    assert decision.C2_LAYER2_MIN_PASS == 8
    assert decision.C2_N_GROUPS == 8
    assert decision.C3_LAYER1_SLACK == 2
    assert decision.C3_LAYER2_MAX_EXCEED == 0
    assert decision.C4_LAYER1_Z_MEDIAN_MAX == 2.0
    assert decision.C4_LAYER2_Z_MEDIAN_MAX == 1.0
    assert decision.C4_LAYER2_Z_MAX_MAX == 5.0
    assert decision.C6_CPU_MIN_MU_PER_S == 1.0e5
    assert decision.C6_GPU_MIN_MU_PER_S == 1.0e6
    assert decision.C5_LAYER1_RECORDS == ("12355", "12356", "12357")
    assert decision.C5_LAYER2_RECORDS == ("12354", "12355", "12356", "12357")
    assert decision.SEEDS == (20261106, 20261107, 20261108)
    assert decision.LAYER1_CONDITIONS == ("C1", "C2", "C3", "C4", "C6")
    assert decision.TIE_BREAK_ORDER[:4] == ("B0", "B0phi", "B0e", "B5")


def test_interpretations_documented():
    assert len(decision.INTERPRETATIONS) >= 10
    joined = " ".join(decision.INTERPRETATIONS)
    for keyword in ("C1", "C2", "C3", "C4", "C5", "C6", "tie-break", "淘汰", "种子"):
        assert keyword in joined


# --------------------------------------------------------------------------
# C1
# --------------------------------------------------------------------------
def test_c1_budget_values():
    assert c1_budget(0) == pytest.approx(0.0)
    assert c1_budget(2) == pytest.approx(1.0)
    assert c1_budget(3) == pytest.approx(1.5)
    assert c1_budget(4) == pytest.approx(2.0)


def test_c1_pass_baseline_zero_only_zero_passes():
    assert c1_pass(0, 0) is True
    assert c1_pass(1, 0) is False


def test_c1_pass_baseline_two():
    assert c1_pass(0, 2) is True
    assert c1_pass(1, 2) is True
    assert c1_pass(2, 2) is False


def test_c1_pass_baseline_three():
    assert c1_pass(1, 3) is True
    assert c1_pass(2, 3) is False


def test_c1_pass_rejects_bad_input():
    with pytest.raises(ValueError):
        c1_pass(None, 2)
    with pytest.raises(ValueError):
        c1_pass(1, -1)
    with pytest.raises(ValueError):
        c1_budget("x")


# --------------------------------------------------------------------------
# C6
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "speed,expected",
    [
        ({"cpu_mu_per_s": 1.0e5, "gpu_mu_per_s": 1.0e6}, True),
        ({"cpu_mu_per_s": 9.9e4, "gpu_mu_per_s": 1.0e6}, False),
        ({"cpu_mu_per_s": 1.0e5, "gpu_mu_per_s": 9.9e5}, False),
        ({"cpu_mu_per_s": 1.0e5}, False),
        ({"gpu_mu_per_s": 1.0e6}, False),
        (None, False),
        ({}, False),
        ({"cpu_mu_per_s": float("nan"), "gpu_mu_per_s": 1.0e6}, False),
    ],
)
def test_c6_pass(speed, expected):
    assert c6_pass(speed) is expected


# --------------------------------------------------------------------------
# 最好的基线
# --------------------------------------------------------------------------
def test_best_baselines_per_metric():
    records = [
        rec("B0", family="baseline", f3=2, f5=5, c2=6, c3=0, z_median=1.0),
        rec("B0phi", family="baseline", f3=5, f5=1, c2=7, c3=2, z_median=0.4),
        rec("B0e", family="baseline", f3=6, f5=3, c2=8, c3=3, z_median=0.9),
    ]
    best = best_baselines(records, layer=1)
    assert best["names"] == {
        "C1_f3": "B0",
        "C1_f5": "B0phi",
        "C2": "B0e",
        "C3": "B0",
        "C4": "B0phi",
    }
    assert best["values"]["C1_f3"] == 2
    assert best["values"]["C2"] == 8
    assert decision.best_baseline_name(best, "C4") == "B0phi"
    assert decision.best_baseline_value(best, "C4") == pytest.approx(0.4)


def test_best_baselines_layer2_includes_b5():
    records = second_pool()
    best = best_baselines(records, layer=2)
    assert best["pool"] == ["B0", "B0phi", "B0e", "B5"]
    assert best["names"]["C1_f3"] == "B5"
    assert best["names"]["C4"] == "B5"


def test_best_baselines_extra_names():
    records = second_pool() + [
        rec("F1", family="cnn", f3=0, f5=0, c2=9, c3=0, z_median=0.1)
    ]
    without = best_baselines(records, layer=2)
    with_extra = best_baselines(records, layer=2, extra_names=("F1",))
    assert without["names"]["C2"] == "B5"
    assert with_extra["names"]["C2"] == "F1"
    assert "F1" in with_extra["pool"]
    assert without["missing_baselines"] == []


def test_best_baselines_tie_break_prefers_b0():
    records = [
        rec("B0e", family="baseline", f3=1, f5=1, c2=8, c3=0, z_median=0.5),
        rec("B0", family="baseline", f3=2, f5=2, c2=8, c3=0, z_median=0.5),
        rec("B0phi", family="baseline", f3=3, f5=3, c2=8, c3=0, z_median=0.5),
    ]
    best = best_baselines(records, layer=1)
    entry = best["metrics"]["C4"]
    assert entry["tied"] == ["B0", "B0phi", "B0e"]
    assert entry["name"] == "B0"
    assert entry["tie_broken"] is True
    assert any(item["metric"] == "C4" for item in best["ties"])


def test_best_baselines_missing_metric():
    records = [
        rec("B0", family="baseline", f3=1, f5=1, z_median=None),
        rec("B0phi", family="baseline", f3=2, f5=2, z_median=None),
        rec("B0e", family="baseline", f3=3, f5=3, z_median=None),
    ]
    best = best_baselines(records, layer=1)
    entry = best["metrics"]["C4"]
    assert entry["missing"] is True
    assert entry["name"] is None
    assert best["missing"][0]["metric"] == "C4"


def test_best_baselines_missing_baseline_and_bad_layer():
    best = best_baselines([rec("B0", f3=1, f5=1)], layer=1)
    assert best["missing_baselines"] == ["B0phi", "B0e"]
    with pytest.raises(ValueError):
        best_baselines([], layer=3)


# --------------------------------------------------------------------------
# 第一层
# --------------------------------------------------------------------------
def test_first_layer_all_pass():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(), best, b0_record=pool[0])
    assert out["verdict"] == "pass"
    assert out["n_pass"] == 5
    assert out["eliminated"] is False
    assert out["failed"] == []
    assert out["checks"]["C1_f3"]["baseline"] == "B0e"
    assert out["checks"]["C1_f3"]["threshold"] == pytest.approx(1.5)
    assert out["checks"]["C3"]["threshold"] == 2
    assert out["fallback"] is None


def test_first_layer_c1_f3_fail_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(f3=2), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["conditions"]["C1"] is False
    assert out["checks"]["C1_f3"]["pass"] is False
    assert out["failed"] == ["C1_f3"]


def test_first_layer_c1_f5_fail_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(f5=2), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["conditions"]["C1"] is False
    assert out["failed"] == ["C1_f5"]


def test_first_layer_c2_fail_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(c2=5), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["failed"] == ["C2"]
    assert out["checks"]["C2"]["threshold"] == 6


def test_first_layer_c4_fail_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(z_median=2.5), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["failed"] == ["C4"]
    assert out["checks"]["C4"]["threshold"] == pytest.approx(2.0)


def test_first_layer_c5_fail_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    candidate = layer1_candidate(c5=c5_block(f3=2, f5=1, c2=8, c3=5, z=1.0))
    out = first_layer(candidate, best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["conditions"]["C5"] is False
    assert out["failed"] == ["C5"]
    assert out["C5"]["per_record"]["12355"]["checks"]["C3_exceed"]["pass"] is False


def test_first_layer_c5_missing_is_not_obvious():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(c5=None), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["failed"] == ["C5"]
    assert out["C5"]["pass"] is False


def test_first_layer_c3_fail_is_unusable():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(c3=3), best, b0_record=pool[0])
    assert out["verdict"] == "unusable"
    assert out["eliminated"] is True
    assert out["conditions"]["C3"] is False
    assert out["fallback"] is None


def test_first_layer_c6_none_is_unusable():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(c6=None), best, b0_record=pool[0])
    assert out["verdict"] == "unusable"
    assert out["checks"]["C6"]["pass"] is False
    assert out["checks"]["C6"]["missing"] == "candidate"


def test_first_layer_c6_low_gpu_is_unusable():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(c6=LOW_GPU), best, b0_record=pool[0])
    assert out["verdict"] == "unusable"
    assert out["conditions"]["C6"] is False


def test_first_layer_external_elimination():
    pool = layer1_pool()
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(eliminated=True), best, b0_record=pool[0])
    assert out["verdict"] == "unusable"
    assert out["externally_eliminated"] is True
    assert "外部标记已淘汰" in " ".join(out["notes"])


def test_first_layer_c1_baseline_zero_requires_zero():
    pool = [
        rec("B0", family="baseline", f3=0, f5=0, c2=8, c3=0, z_median=0.5, c5=c5_block()),
        rec("B0phi", family="baseline", f3=2, f5=2, c2=7, c3=1, z_median=0.9, c5=c5_block()),
        rec("B0e", family="baseline", f3=3, f5=3, c2=8, c3=1, z_median=0.7, c5=c5_block()),
    ]
    best = best_baselines(pool, layer=1)
    assert best["names"]["C1_f3"] == "B0"
    out = first_layer(layer1_candidate(f3=1), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    assert out["checks"]["C1_f3"]["threshold"] == pytest.approx(0.0)
    assert out["checks"]["C1_f3"]["pass"] is False


def test_first_layer_fallback_picks_c4_smallest_qualifying_baseline():
    pool = [
        rec("B0", family="baseline", f3=4, f5=2, c2=6, c3=0, z_median=0.9, c5=c5_block()),
        rec(
            "B0phi",
            family="baseline",
            f3=5,
            f5=3,
            c2=7,
            c3=0,
            z_median=0.4,
            c5=c5_block(),
            c6=SLOW_CPU,
        ),
        rec("B0e", family="baseline", f3=6, f5=4, c2=8, c3=2, z_median=0.7, c5=c5_block()),
    ]
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(f3=5), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    fallback = out["fallback"]
    assert fallback["name"] == "B0e"
    assert fallback["pool_used"] == "metric_best"
    assert fallback["candidates"] == ["B0", "B0e"]


def test_first_layer_fallback_uses_full_pool_when_metric_best_all_fail():
    pool = [
        rec("B0", family="baseline", f3=4, f5=2, c2=8, c3=0, z_median=0.9, c5=c5_block(), c6=SLOW_CPU),
        rec("B0phi", family="baseline", f3=5, f5=3, c2=6, c3=1, z_median=0.95, c5=c5_block(), c6=SLOW_CPU),
        rec("B0e", family="baseline", f3=6, f5=5, c2=7, c3=2, z_median=1.0, c5=c5_block()),
    ]
    best = best_baselines(pool, layer=1)
    out = first_layer(layer1_candidate(f3=5), best, b0_record=pool[0])
    assert out["verdict"] == "not_obvious"
    fallback = out["fallback"]
    assert fallback["pool_used"] == "first_layer_pool"
    assert fallback["name"] == "B0e"


# --------------------------------------------------------------------------
# 第二层
# --------------------------------------------------------------------------
def test_second_layer_sota():
    pool = second_pool()
    out = run_second(second_candidate(), pool, seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "sota"
    assert out["failed"] == []
    assert out["seeds"]["stable"] is True
    assert out["first_layer_verdict"] == "pass"
    assert out["relative"]["pass"] is True


def test_second_layer_requires_layer1_pass():
    pool = second_pool()
    layer1_best = best_baselines(layer1_pool(), layer=1)
    not_obvious = first_layer(layer1_candidate(f3=2), layer1_best, b0_record=layer1_pool()[0])
    with pytest.raises(ValueError):
        second_layer(not_obvious, pool, seed_verdicts=STABLE_SEEDS)
    with pytest.raises(ValueError):
        second_layer(rec("K", f3=1, f5=1, c2=8, c3=0, z_median=0.5), pool, seed_verdicts=STABLE_SEEDS)
    with pytest.raises(ValueError):
        second_layer(second_candidate(), pool, seed_verdicts=STABLE_SEEDS, first_layer_verdict="unusable")


def test_second_layer_accepts_explicit_layer1_pass():
    pool = second_pool()
    out = second_layer(
        second_candidate(),
        pool,
        seed_verdicts=STABLE_SEEDS,
        first_layer_verdict="pass",
    )
    assert out["verdict"] == "sota"


def test_second_layer_c1_fail():
    out = run_second(second_candidate(f3=5), second_pool(), seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["absolute"]["C1_f3"]["pass"] is False
    assert out["absolute"]["C1_f3"]["threshold"] == 4


def test_second_layer_c2_fail():
    out = run_second(second_candidate(c2=7), second_pool(), seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["absolute"]["C2"]["pass"] is False
    assert out["absolute"]["C2"]["threshold"] == 8


def test_second_layer_c3_one_cell_exceeds():
    pool = second_pool()
    out = run_second(second_candidate(c3=1, z_median=0.5), pool, seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["absolute"]["C3"]["pass"] is False
    assert out["absolute"]["C3"]["threshold"] == 0


def test_second_layer_c4_max_fail():
    out = run_second(second_candidate(z_max=5.1), second_pool(), seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["absolute"]["C4_max"]["pass"] is False
    assert out["absolute"]["C4_max"]["threshold"] == pytest.approx(5.0)
    assert out["absolute"]["C4_median"]["pass"] is True


def test_second_layer_dominance_c4_fail():
    pool = second_pool()
    out = run_second(second_candidate(z_median=0.7), pool, seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["absolute"]["C4_median"]["pass"] is True
    assert {"baseline": "B5", "metric": "C4"} in out["relative"]["failures"]


def test_second_layer_other_family_must_not_be_beaten():
    pool = second_pool()
    other = rec(
        "F1",
        family="cnn",
        f3=6,
        f5=6,
        c2=6,
        c3=5,
        z_median=0.1,
        z_max=1.0,
        c5=c5_block(),
        c6={"cpu_mu_per_s": 5.0e5, "gpu_mu_per_s": 5.0e6},
    )
    out = run_second(second_candidate(), pool + [other], seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert {"baseline": "F1", "metric": "C4"} in out["relative"]["failures"]


def test_second_layer_c5_fail():
    bad_c5 = c5_block(f3=1, f5=1, c2=8, c3=0, z=1.0)
    bad_c5["12354"] = {"C1_f3": 1, "C1_f5": 1, "C2_pass": 8, "C3_exceed": 5, "C4_z_median": 1.0}
    out = run_second(second_candidate(c5=bad_c5), second_pool(), seed_verdicts=STABLE_SEEDS)
    assert out["verdict"] == "not_sota"
    assert out["C5"]["pass"] is False
    assert "C5" in out["failed"]
    assert out["C5"]["per_record"]["12354"]["checks"]["C3_exceed"]["pass"] is False


def test_second_layer_seeds_disagree_is_unstable():
    seeds = {20261106: 1, 20261107: 1, 20261108: 0}
    out = run_second(second_candidate(), second_pool(), seed_verdicts=seeds)
    assert out["verdict"] == "unstable"
    assert out["seeds"]["stable"] is False
    assert out["seeds"]["spread"] == {"min": 0, "max": 1, "range": 1}
    assert "seeds" in out["failed"]


def test_second_layer_seeds_missing_is_unstable():
    out = run_second(
        second_candidate(), second_pool(), seed_verdicts={20261106: 1, 20261107: 1}
    )
    assert out["verdict"] == "unstable"
    assert out["seeds"]["complete"] is False
    assert out["seeds"]["missing_seeds"] == [20261108]


def test_second_layer_c6_dominance_toggle():
    candidate = second_candidate(
        c6={"cpu_mu_per_s": 1.0e6, "gpu_mu_per_s": 1.0e7}
    )
    strict = run_second(candidate, second_pool(), seed_verdicts=STABLE_SEEDS)
    lenient = run_second(
        candidate,
        second_pool(),
        seed_verdicts=STABLE_SEEDS,
        enforce_c6_dominance=False,
    )
    assert strict["verdict"] == "not_sota"
    assert lenient["verdict"] == "sota"


# --------------------------------------------------------------------------
# 种子稳定性
# --------------------------------------------------------------------------
def test_seed_stability_all_equal():
    out = seed_stability({20261106: 1, 20261107: 1, 20261108: 1})
    assert out["stable"] is True
    assert out["verdict"] == "stable"
    assert out["spread"] is None


def test_seed_stability_disagreement_reports_spread():
    out = seed_stability({20261106: 1, 20261107: 0, 20261108: 1})
    assert out["stable"] is False
    assert out["distinct"] == [0, 1]
    assert out["spread"] == {"min": 0, "max": 1, "range": 1}


def test_seed_stability_accepts_list_and_missing_seed():
    same = seed_stability([1, 1, 1])
    assert same["stable"] is True
    assert same["raw"] == {20261106: 1, 20261107: 1, 20261108: 1}
    assert same["required_seeds"] == list(SEEDS)
    short = seed_stability([1, 1])
    assert short["complete"] is False
    assert short["stable"] is False


def test_seed_stability_accepts_string_verdicts():
    out = seed_stability({20261106: "pass", 20261107: "sota", 20261108: "1"})
    assert out["stable"] is True
    out_bad = seed_stability({20261106: "pass", 20261107: "not_sota", 20261108: 1})
    assert out_bad["stable"] is False


# --------------------------------------------------------------------------
# 家族排序
# --------------------------------------------------------------------------
def test_rank_family_orders_by_pass_count_then_z():
    results = rank_results(
        [
            dict(name="K1", f3=2, f5=2, c2=8, c3=0, z_median=0.9),
            dict(name="K2", f3=2, f5=2, c2=8, c3=0, z_median=0.8),
            dict(name="K3", f3=3, f5=2, c2=8, c3=0, z_median=0.5),
            dict(name="K4", f3=2, f5=2, c2=5, c3=0, z_median=0.4),
        ]
    )
    ranked = rank_family(results)
    assert [entry["name"] for entry in ranked] == ["K2", "K1", "K4", "K3"]
    assert [entry["n_pass"] for entry in ranked] == [5, 5, 4, 4]
    assert ranked[0]["rank"] == 1
    assert ranked[0]["key"]["c4_z_median"] == pytest.approx(0.8)


def test_rank_family_c1_total_then_params():
    results = rank_results(
        [
            dict(name="A", f3=1, f5=1, c2=8, c3=0, z_median=0.5, params=100),
            dict(name="B", f3=2, f5=2, c2=8, c3=0, z_median=0.5, params=100),
            dict(name="C", f3=1, f5=1, c2=8, c3=0, z_median=0.5, params=500),
        ]
    )
    ranked = rank_family(results)
    assert [entry["name"] for entry in ranked] == ["A", "C", "B"]
    assert ranked[0]["key"]["c1_exceed_total"] == 2
    assert ranked[2]["key"]["c1_exceed_total"] == 4


def test_rank_family_name_tiebreak_is_deterministic():
    results = rank_results(
        [
            dict(name="K2", f3=1, f5=1, c2=8, c3=0, z_median=0.5, params=10),
            dict(name="K1", f3=1, f5=1, c2=8, c3=0, z_median=0.5, params=10),
        ]
    )
    ranked = rank_family(results)
    assert [entry["name"] for entry in ranked] == ["K1", "K2"]
    assert ranked[0]["tie_break"] == "name"
    assert ranked[0]["tied_with"] == ["K2"]


def test_rank_family_excludes_eliminated():
    results = rank_results(
        [
            dict(name="K1", f3=1, f5=1, c2=8, c3=0, z_median=0.5),
            dict(name="K9", f3=1, f5=1, c2=8, c3=5, z_median=0.1),
        ]
    )
    assert results[1]["verdict"] == "unusable"
    ranked = rank_family(results)
    assert [entry["name"] for entry in ranked] == ["K1"]


def test_rank_family_raw_records_need_best():
    pool = rank_pool()
    best = best_baselines(pool, layer=1)
    raw = [
        rec("K1", f3=2, f5=2, c2=8, c3=0, z_median=0.9, c5=c5_block()),
        rec("K2", f3=2, f5=2, c2=8, c3=0, z_median=0.8, c5=c5_block()),
    ]
    ranked = rank_family(raw, best=best, b0_record=pool[0])
    assert [entry["name"] for entry in ranked] == ["K2", "K1"]
    with pytest.raises(ValueError):
        rank_family(raw)


# --------------------------------------------------------------------------
# K_sim 选择
# --------------------------------------------------------------------------
def test_select_k_sim_both_families():
    cnf = rank_results([dict(name="K2", f3=2, f5=2, c2=8, c3=0, z_median=0.8)])
    cfm = rank_results([dict(name="F1", family="cfm", f3=5, f5=2, c2=8, c3=0, z_median=1.5)])
    out = select_k_sim(cnf, cfm)
    assert out["k_sim"] == "K2"
    assert out["other_family"] == "F1"
    assert out["selected_family"] == "cnf"
    assert out["families_fully_eliminated"] == []
    assert out["delivery"]["kind"] == "k_sim"
    assert out["comparison"]["winner"]["name"] == "K2"


def test_select_k_sim_cnf_all_eliminated():
    cnf = rank_results(
        [dict(name="K9", f3=1, f5=1, c2=8, c3=5, z_median=0.1)]
    )
    cfm = rank_results([dict(name="F1", family="cfm", f3=5, f5=2, c2=8, c3=0, z_median=1.5)])
    out = select_k_sim(cnf, cfm)
    assert out["k_sim"] == "F1"
    assert out["other_family"] is None
    assert out["selected_family"] == "cfm"
    assert out["families_fully_eliminated"] == ["cnf"]
    assert "全部淘汰" in " ".join(out["notes"])


def test_select_k_sim_cfm_all_eliminated():
    cnf = rank_results([dict(name="K2", f3=2, f5=2, c2=8, c3=0, z_median=0.8)])
    cfm = rank_results([dict(name="F9", family="cfm", f3=1, f5=1, c2=8, c3=9, z_median=0.1)])
    out = select_k_sim(cnf, cfm)
    assert out["k_sim"] == "K2"
    assert out["other_family"] is None
    assert out["selected_family"] == "cnf"
    assert out["families_fully_eliminated"] == ["cfm"]


def test_select_k_sim_both_eliminated_delivers_baseline():
    cnf = rank_results([dict(name="K9", f3=1, f5=1, c2=8, c3=5, z_median=0.1)])
    cfm = rank_results([dict(name="F9", family="cfm", f3=1, f5=1, c2=8, c3=9, z_median=0.1)])
    out = select_k_sim(cnf, cfm, baselines=rank_pool())
    assert out["k_sim"] is None
    assert out["layer1_verdict"] == "unusable"
    assert out["delivery"]["kind"] == "baseline"
    assert out["delivery"]["name"] == "B0"
    assert out["families_fully_eliminated"] == ["cnf", "cfm"]


def test_select_k_sim_takes_family_first():
    cnf = rank_results(
        [
            dict(name="K1", f3=2, f5=2, c2=8, c3=0, z_median=0.9),
            dict(name="K2", f3=2, f5=2, c2=8, c3=0, z_median=0.8),
        ]
    )
    cfm = rank_results([dict(name="F1", family="cfm", f3=5, f5=2, c2=8, c3=0, z_median=1.5)])
    out = select_k_sim(cnf, cfm)
    assert out["cnf"]["first"] == "K2"
    assert out["cnf"]["ranked"] == ["K2", "K1"]
    assert out["k_sim"] == "K2"


def test_select_k_sim_requires_records():
    with pytest.raises(ValueError):
        select_k_sim([], [])


def test_public_outputs_are_json_serializable():
    import json

    pool = second_pool()
    layer1 = first_layer(
        layer1_candidate(),
        best_baselines(layer1_pool(), layer=1),
        b0_record=layer1_pool()[0],
    )
    layer2 = second_layer(
        second_candidate(),
        pool,
        seed_verdicts=STABLE_SEEDS,
        first_layer_verdict="pass",
    )
    other = rank_results([dict(name="F1", family="cfm", f3=5, f5=2, c2=8, c3=0, z_median=1.5)])
    ksim = select_k_sim([layer1], other, baselines=rank_pool())
    payloads = [
        best_baselines(layer1_pool(), layer=1),
        layer1,
        best_baselines(pool, layer=2),
        layer2,
        ksim,
        seed_stability(STABLE_SEEDS),
    ]
    for payload in payloads:
        encoded = json.dumps(payload, allow_nan=False)
        # 种子字典的键是 int，json 编码后变字符串键（属预期，只要求可序列化）。
        assert isinstance(json.loads(encoded), dict)
