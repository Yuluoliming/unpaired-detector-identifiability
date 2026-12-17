# -*- coding: utf-8 -*-
"""PREREG_G2 v1.1 第 5 / 6 节判定逻辑：纯函数，无文件 IO，仅依赖标准库。

本模块是 T7b S5 的判定核心，供 tools/g2_eval.py 的 decision 子命令接线使用。
所有函数只读输入（绝不修改传入的 record），返回 JSON 友好（dict/list/str/number/bool/None）
的审计结构；不做 IO、不读配置、不依赖 numpy/torch。

公开 API
--------
阈值常量
    FIRST_LAYER_BASELINES = ("B0", "B0phi", "B0e")
    SECOND_LAYER_BASELINES = ("B0", "B0phi", "B0e", "B5")
    TIE_BREAK_ORDER = ("B0", "B0phi", "B0e", "B5")  （并列时固定的名字优先级）
    LAYER1_CONDITIONS = ("C1", "C2", "C3", "C4", "C6")（第 5.3 节的五项通过条件）
    C5_LAYER1_RECORDS / C5_LAYER2_RECORDS / SEEDS
    C6_CPU_MIN_MU_PER_S = 1e5, C6_GPU_MIN_MU_PER_S = 1e6
    C2_LAYER1_MIN_PASS = 6, C2_LAYER2_MIN_PASS = 8, C2_N_GROUPS = 8
    C3_LAYER1_SLACK = 2, C3_LAYER2_MAX_EXCEED = 0
    C4_LAYER1_Z_MEDIAN_MAX = 2.0, C4_LAYER2_Z_MEDIAN_MAX = 1.0,
    C4_LAYER2_Z_MAX_MAX = 5.0, C1_LAYER2_MAX_EXCEED = 4,
    C1_RELATIVE_FRACTION = 0.5, C6_DOMINANCE_ENFORCED = True

C1
    c1_budget(baseline_exceed) -> float：第一层 C1 允许的超出格数（基线 0 -> 0.0，否则 50%）。
    c1_pass(candidate_exceed, baseline_exceed) -> bool

C6
    c6_pass(speed) -> bool：CPU >= 1e5 mu/s 且 GPU >= 1e6 mu/s；None/缺字段/非有限数 -> False。

第 5.2 节 最好的基线
    best_baselines(records, *, layer=1, extra_names=()) -> dict
    返回 {"layer", "pool", "metrics": {metric: entry}, "names", "values", "ties",
    "missing", "missing_baselines", "pool_records"}；metric in
    {"C1_f3", "C1_f5", "C2", "C3", "C4"}，entry 含 name/value/tied/tie_broken/candidates。
    best_baseline_name(best, metric) / best_baseline_value(best, metric)

第 6.1 节 第一层
    first_layer(candidate, best, *, b0_record=None) -> dict
    verdict in {"pass", "not_obvious", "unusable"}；含逐条 checks（value/threshold/pass/
    baseline/baseline_value/comparator）、conditions、n_pass、failed、eliminated、
    C5 明细与 fallback（"不明显"时交付的基线）。

第 6.2 节 第二层
    second_layer(candidate, baselines, *, seed_verdicts, best=None,
    first_layer_verdict=None, enforce_c6_dominance=None) -> dict
    verdict in {"sota", "not_sota", "unstable"}；层一未通过或未提供层一结论时抛 ValueError。

第 5.3/5.4 节 家族排序与 K_sim
    rank_family(records, *, best=None, b0_record=None) -> list
    select_k_sim(cnf_records, cfm_records, *, baselines=None, best=None,
    b0_record=None) -> dict

种子稳定性
    seed_stability(verdicts, *, required_seeds=SEEDS) -> dict

输入 record 约定（由接线层构造）
    name / family / params / metrics{C1,C2,C3,C4,C5,C6} / eliminated(可选)。
    metrics.C1: n_cells, n_cells_exceed_f3, n_cells_exceed_f5
    metrics.C2: n_groups, n_groups_pass
    metrics.C3: n_cells, n_cells_exceed
    metrics.C4: z_median, z_max, z_max_abs
    metrics.C5: None 或 {"12354"|"12355"|"12356"|"12357": {"C1_f3", "C1_f5", "C2_pass",
                "C3_exceed", "C4_z_median"}}
    metrics.C6: None 或 {"cpu_mu_per_s", "gpu_mu_per_s"}

Interpretations（PREREG_G2 未写死处的取舍；逐条见模块常量 INTERPRETATIONS）
----------------------------------------------------------------------
* C1 的 50% 用浮点预算（基线 2 -> 1.0；基线 3 -> 1.5，故候选 1 过、2 不过；基线 0 -> 只准 0）。
* C2 的 8 是 PREREG 第 4.2 节固定分组数（4 个 |eta| 主 bin 乘 2 个电荷），阈值 6/8 与 8/8
  是绝对组数而非比例；metrics.C2.n_groups 只记录进输出供核对，不改变判定。
* C3 的 "正负 3" 即第 4.2 节的"格超出"（offset 或 width 任一 |z|>3）计数，故层二
  "40 格全部在 正负 3 以内" 等价于 n_cells_exceed == 0；"<= 基线 + 2" 按整数计数比较。
* C4 层二"最大值 <= 5" 取 |z| 的最大值：优先 metrics.C4.z_max_abs，缺失时退回 |z_max|。
* C5 层一只在 12355/12356/12357 上与 B0 比较，且 C1 的 f3/f5 是"不多于 B0"（绝对 <=），
  不是 50% 规则；C3 计数 <= B0、C2 通过组数 >= B0、C4 z 中位数 <= B0。
* C5 层二在 12354-12357 四个集上与第 5.2 节的第二层"最好的基线"逐指标比较（用该基线
  在同一集上的同一指标值）。
* C5 缺失（整体 None 或某集/某指标缺数据）一律判不通过，并标 missing。
* C6 缺失同理判不通过。
* 第 5.3 节的"第一层通过条件数"按五项 C1/C2/C3/C4/C6 计，C1 是 f3、f5 同时满足才算一项；
  C5 不计入该计数（仅用于第 6.1/6.2 节判定与报告）。
* 淘汰（C3 或 C6 不满足）的配置不进入家族排序；record["eliminated"]=True 的外部标记
  等价于淘汰，first_layer 直接判 unusable。
* tie-break：所有并列（最好的基线与排序）最终按 B0 < B0phi < B0e < B5 < 其他名字
  字典序；best_baselines 返回 tied/tie_broken，rank_family 返回 tied_with/tie_break。
* 任何候选/基线指标缺失（None、非数值、非有限数）按"不通过"处理并标 missing：
  不能把"没测"当成"达标"。
* "不明显"回退：候选集 = 第 5.2 节各指标最好基线的并集（PREREG 原文"第一层最好的基线中"），
  要求自身满足 C3（<= 最好 C3 基线 + 2）与 C6，多个时取 C4 z 中位数最小者；
  若该并集无人满足，退回第一层整个基线池再筛一次，并在 fallback["pool_used"] 写明。
* 第二层前置条件：必须传 first_layer() 结果或显式 first_layer_verdict="pass"；
  未通过或未知都抛 ValueError（PREREG 第 6.2 节"前提：第一层通过"）。
* 种子稳定性：三个种子（20261106 主种子、20261107、20261108）的层二通过标志必须齐全
  且一致；缺任一种子按"无法证明稳定"处理（稳定=False，verdict=unstable）。
* 层二判定优先级：种子不稳定/不齐 -> "unstable"；否则全部绝对阈值 + 相对支配 + C5
  都通过 -> "sota"；否则 "not_sota"。
* 层二"每一项都不得劣于其中任何一个"覆盖 C1 f3/f5、C2、C3、C4 与 C6（速度不劣于基线）；
  基线缺该项则跳过该比较并记 skipped，候选缺该项则已由绝对阈值判失败。
* C6 支配默认强制执行（C6_DOMINANCE_ENFORCED=True，更严的读法），可用 second_layer
  的 enforce_c6_dominance 参数逐次关闭；这是留给人工裁决的一个点。
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Mapping, Sequence

__all__ = [
    "FIRST_LAYER_BASELINES",
    "SECOND_LAYER_BASELINES",
    "TIE_BREAK_ORDER",
    "LAYER1_CONDITIONS",
    "C5_LAYER1_RECORDS",
    "C5_LAYER2_RECORDS",
    "SEEDS",
    "C1_RELATIVE_FRACTION",
    "C1_LAYER2_MAX_EXCEED",
    "C2_N_GROUPS",
    "C2_LAYER1_MIN_PASS",
    "C2_LAYER2_MIN_PASS",
    "C3_LAYER1_SLACK",
    "C3_LAYER2_MAX_EXCEED",
    "C4_LAYER1_Z_MEDIAN_MAX",
    "C4_LAYER2_Z_MEDIAN_MAX",
    "C4_LAYER2_Z_MAX_MAX",
    "C6_CPU_MIN_MU_PER_S",
    "C6_GPU_MIN_MU_PER_S",
    "C6_DOMINANCE_ENFORCED",
    "INTERPRETATIONS",
    "c1_budget",
    "c1_pass",
    "c6_pass",
    "best_baselines",
    "best_baseline_name",
    "best_baseline_value",
    "first_layer",
    "second_layer",
    "rank_family",
    "select_k_sim",
    "seed_stability",
]

# --------------------------------------------------------------------------
# 阈值：与 PREREG_G2 v1.1 第 6.1 / 6.2 节逐字一致，不得自行放宽
# --------------------------------------------------------------------------
FIRST_LAYER_BASELINES: tuple[str, ...] = ("B0", "B0phi", "B0e")
SECOND_LAYER_BASELINES: tuple[str, ...] = ("B0", "B0phi", "B0e", "B5")
TIE_BREAK_ORDER: tuple[str, ...] = ("B0", "B0phi", "B0e", "B5")
LAYER1_CONDITIONS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C6")

C5_LAYER1_RECORDS: tuple[str, ...] = ("12355", "12356", "12357")
C5_LAYER2_RECORDS: tuple[str, ...] = ("12354", "12355", "12356", "12357")
SEEDS: tuple[int, ...] = (20261106, 20261107, 20261108)

C1_RELATIVE_FRACTION = 0.5
C1_LAYER2_MAX_EXCEED = 4

C2_N_GROUPS = 8
C2_LAYER1_MIN_PASS = 6
C2_LAYER2_MIN_PASS = 8

C3_LAYER1_SLACK = 2
C3_LAYER2_MAX_EXCEED = 0

C4_LAYER1_Z_MEDIAN_MAX = 2.0
C4_LAYER2_Z_MEDIAN_MAX = 1.0
C4_LAYER2_Z_MAX_MAX = 5.0

C6_CPU_MIN_MU_PER_S = 1.0e5
C6_GPU_MIN_MU_PER_S = 1.0e6

# 层二"每一项都不得劣于其中任何一个"是否包含 C6（速度支配）。默认强制（更严的读法）。
C6_DOMINANCE_ENFORCED = True

_C5_FIELDS: tuple[tuple[str, str], ...] = (
    ("C1_f3", "<="),
    ("C1_f5", "<="),
    ("C2_pass", ">="),
    ("C3_exceed", "<="),
    ("C4_z_median", "<="),
)

# metric -> (metrics 子块, 字段, 方向)
_METRIC_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("C1_f3", "C1", "n_cells_exceed_f3", "min"),
    ("C1_f5", "C1", "n_cells_exceed_f5", "min"),
    ("C2", "C2", "n_groups_pass", "max"),
    ("C3", "C3", "n_cells_exceed", "min"),
    ("C4", "C4", "z_median", "min"),
)

VERDICT_PASS = "pass"
VERDICT_NOT_OBVIOUS = "not_obvious"
VERDICT_UNUSABLE = "unusable"
VERDICT_SOTA = "sota"
VERDICT_NOT_SOTA = "not_sota"
VERDICT_UNSTABLE = "unstable"

INTERPRETATIONS: tuple[str, ...] = (
    "C1 的 50% 用浮点预算实现：基线 0 -> 预算 0.0（候选必须为 0）；基线 2 -> 1.0；"
    "基线 3 -> 1.5，因此候选 1 通过、候选 2 不通过。",
    "C2 的分母 8 来自 PREREG 第 4.2 节的固定分组（4 个 |eta| 主 bin 乘 2 个电荷）；"
    "层一 6/8、层二 8/8 都是绝对组数而不是比例。若 metrics.C2.n_groups 不是 8，仍按绝对"
    "组数判定，并把 n_groups 记进 check 供报告核对。",
    "C3 的 '正负 3' 就是第 4.2 节定义的'格超出'（offset 或 width 任一 |z|>3）计数，因此层二"
    "'40 格全部在 正负 3 以内' 等价于 n_cells_exceed == 0；层二的 40 格只作为 n_cells 记录，"
    "不额外作为通过条件。",
    "C4 层二'最大值 <= 5' 取 |z| 的最大值：优先 metrics.C4.z_max_abs，缺失时退回 |z_max|。",
    "C5 层一：只在 12355/12356/12357 三个集上与 B0 比较；C1 的 f3、f5 两个计数分别"
    "'不多于 B0'（绝对 <=，不是 C1 的 50% 规则），C3 计数 <= B0，C2 通过组数 >= B0，"
    "C4 z 中位数 <= B0。任一项缺失或更差即 C5 不通过。",
    "C5 层二：在 12354、12355、12356、12357 四个集上，与第 5.2 节选出的第二层'最好的基线'"
    "（按指标分别选，池 = B0/B0phi/B0e/B5）逐指标比较，用该基线在同一集上的同一指标值作阈值。",
    "C5 缺失（整体 None，或某集/某指标缺数据）视为不通过并标 missing；与 C6 缺失的处理一致："
    "无法证实即不计通过。",
    "C6：CPU >= 1e5 mu/s 且 GPU >= 1e6 mu/s；C6 为 None、缺字段、非有限数均判不通过。",
    "第 5.3 节的'第一层通过条件数'按 PREREG 的五项 C1、C2、C3、C4、C6 计，C1 作为一项"
    "（f3 与 f5 同时满足才算通过）；C5 不计入该计数。由于第 5.5 节淘汰 C3/C6 不满足者，"
    "进入排序的配置该计数实际落在 2-5。",
    "淘汰：C3 或 C6 不满足即 eliminated，不参加家族排序；record['eliminated']=True 的"
    "外部标记（第二段复用）等价于淘汰，first_layer 对这类记录直接判 unusable 并记录原因。",
    "所有并列（最好的基线与家族排序）按固定优先级 B0 < B0phi < B0e < B5 < 其他名字字典序"
    "决定；best_baselines 返回 tied/tie_broken，rank_family 返回 tied_with/tie_break 供审计。",
    "候选或基线的指标缺失（None、非数值、非有限数）一律按不通过处理并标 missing："
    "不把'没测'当作'达标'。",
    "'不明显'回退的候选集是第 5.2 节各指标最好基线的并集（PREREG 原文'第一层最好的基线中'），"
    "要求该基线自身满足 C3（<= 最好 C3 基线 + 2）与 C6，多个时取 C4 z 中位数最小者，"
    "仍并列按 tie-break；若并集无人满足，退回第一层整个基线池 {B0, B0phi, B0e} 再筛，"
    "并在 fallback['pool_used'] 写明用的是哪个池。",
    "第二层前置条件：必须以 first_layer() 结果或显式 first_layer_verdict='pass' 调用；"
    "层一未通过（not_obvious/unusable）或未提供层一结论都抛 ValueError"
    "（PREREG 第 6.2 节 '前提：第一层通过'）。",
    "种子稳定性：三个种子（20261106 主种子、20261107、20261108）的层二通过标志必须齐全"
    "且一致；缺任一种子按'无法证明稳定'处理（stable=False，verdict=unstable）。"
    "PREREG 只写'不一致判不稳定'，缺数据是不稳定的补充取舍。",
    "层二判定优先级：种子不稳定/不齐 -> 'unstable'；否则全部绝对阈值、相对支配与 C5 "
    "都通过 -> 'sota'；否则 'not_sota'。",
    "层二'每一项都不得劣于其中任何一个'覆盖 C1 f3/f5、C2、C3、C4 与 C6（速度不劣于基线）；"
    "基线缺该项则跳过该比较并记 skipped，候选缺该项则已由绝对阈值判失败。C6 支配默认"
    "强制执行（C6_DOMINANCE_ENFORCED=True，更严的读法），可用 second_layer 的 "
    "enforce_c6_dominance 参数逐次关闭——此点建议人工裁决。",
    "本模块只读输入：不修改传入 record，不做文件 IO，不依赖 numpy/torch；所有返回值"
    "（除 metrics 中的原值）都是 JSON 友好的纯 Python 对象。",
)


# --------------------------------------------------------------------------
# 基础读取
# --------------------------------------------------------------------------
def _as_number(value: Any) -> int | float | None:
    """把 record 里的数值安全地转成 int/float；bool、None、非有限数一律视为缺失。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        if isinstance(value, numbers.Integral):
            return int(value)
        return number
    return None


def _num(record: Mapping[str, Any], section: str, field: str) -> int | float | None:
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    block = metrics.get(section)
    if not isinstance(block, Mapping):
        return None
    return _as_number(block.get(field))


def _record_name(record: Mapping[str, Any]) -> str:
    name = record.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"record without a usable 'name': {record!r}")
    return name


def _record_map(records: Sequence[Mapping[str, Any]], *, what: str) -> dict[str, Mapping[str, Any]]:
    by_name: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"{what} entries must be mappings, got {type(record).__name__}")
        name = _record_name(record)
        if name in by_name:
            raise ValueError(f"duplicate record name {name!r} in {what}")
        by_name[name] = record
    return by_name


def _is_layer1_result(entry: Any) -> bool:
    return (
        isinstance(entry, Mapping)
        and isinstance(entry.get("record"), Mapping)
        and "conditions" in entry
        and "verdict" in entry
    )


def _as_record(entry: Any) -> Mapping[str, Any]:
    """接受原始 record 或 first_layer() 结果，统一取出 record。"""
    if not isinstance(entry, Mapping):
        raise TypeError(f"expected a record mapping, got {type(entry).__name__}")
    if _is_layer1_result(entry):
        return entry["record"]  # type: ignore[return-value]
    return entry


def _name_priority(name: str) -> tuple[int, str]:
    try:
        return (TIE_BREAK_ORDER.index(name), "")
    except ValueError:
        return (len(TIE_BREAK_ORDER), str(name))


def _inf(value: Any) -> float:
    number = _as_number(value)
    return math.inf if number is None else float(number)


def _fmt_count(value: Any) -> Any:
    number = _as_number(value)
    if number is None:
        return value
    if isinstance(number, float) and number.is_integer():
        return int(number)
    return number


def _speed(record: Mapping[str, Any]) -> dict[str, Any] | None:
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    speed = metrics.get("C6")
    if not isinstance(speed, Mapping):
        return None
    return {
        "cpu_mu_per_s": _as_number(speed.get("cpu_mu_per_s")),
        "gpu_mu_per_s": _as_number(speed.get("gpu_mu_per_s")),
    }


def _z_max_abs(record: Mapping[str, Any]) -> int | float | None:
    value = _num(record, "C4", "z_max_abs")
    if value is not None:
        return value
    signed = _num(record, "C4", "z_max")
    return None if signed is None else abs(signed)


def _c5_normalized(record: Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    if not isinstance(record, Mapping):
        return None
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    block = metrics.get("C5")
    if not isinstance(block, Mapping):
        return None
    out: dict[str, dict[str, Any]] = {}
    for key, entry in block.items():
        if not isinstance(entry, Mapping):
            continue
        out[str(key)] = {
            "C1_f3": _as_number(entry.get("C1_f3")),
            "C1_f5": _as_number(entry.get("C1_f5")),
            "C2_pass": _as_number(entry.get("C2_pass")),
            "C3_exceed": _as_number(entry.get("C3_exceed")),
            "C4_z_median": _as_number(entry.get("C4_z_median")),
        }
    return out or None


def _c6_ok(speed: Mapping[str, Any] | None) -> bool:
    if not isinstance(speed, Mapping):
        return False
    cpu = _as_number(speed.get("cpu_mu_per_s"))
    gpu = _as_number(speed.get("gpu_mu_per_s"))
    if cpu is None or gpu is None:
        return False
    return cpu >= C6_CPU_MIN_MU_PER_S and gpu >= C6_GPU_MIN_MU_PER_S


# --------------------------------------------------------------------------
# 第 6.1 节 C1 / C6 基础规则
# --------------------------------------------------------------------------
def _require_count(value: Any, label: str) -> int | float:
    number = _as_number(value)
    if number is None:
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    if number < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return number


def c1_budget(baseline_exceed: Any) -> float:
    """第一层 C1 允许的超出格数：基线 0 -> 0.0，否则 50% 基线。"""
    baseline = _require_count(baseline_exceed, "baseline_exceed")
    if baseline == 0:
        return 0.0
    return C1_RELATIVE_FRACTION * float(baseline)


def c1_pass(candidate_exceed: Any, baseline_exceed: Any) -> bool:
    """候选超出格数是否满足 PREREG 第 6.1 节的 C1 相对规则（基线 0 时要求候选 0）。"""
    candidate = _require_count(candidate_exceed, "candidate_exceed")
    baseline = _require_count(baseline_exceed, "baseline_exceed")
    if baseline == 0:
        return candidate == 0
    return candidate <= C1_RELATIVE_FRACTION * float(baseline)


def c6_pass(speed: Any) -> bool:
    """C6：CPU >= 1e5 mu/s 且 GPU >= 1e6 mu/s；None / 缺字段 / 非有限数 -> False。"""
    return _c6_ok(speed if isinstance(speed, Mapping) else None)


# --------------------------------------------------------------------------
# 第 5.2 节 最好的基线（按指标分别取）
# --------------------------------------------------------------------------
def _compact_record(record: Mapping[str, Any]) -> dict[str, Any]:
    speed = _speed(record)
    return {
        "name": _record_name(record),
        "C1_f3": _num(record, "C1", "n_cells_exceed_f3"),
        "C1_f5": _num(record, "C1", "n_cells_exceed_f5"),
        "C2": _num(record, "C2", "n_groups_pass"),
        "C3": _num(record, "C3", "n_cells_exceed"),
        "C4": _num(record, "C4", "z_median"),
        "C4_z_max": _z_max_abs(record),
        "C5": _c5_normalized(record),
        "C6": speed,
        "C6_pass": _c6_ok(speed),
        "externally_eliminated": bool(record.get("eliminated")),
    }


def best_baselines(
    records: Sequence[Mapping[str, Any]],
    *,
    layer: int = 1,
    extra_names: Sequence[str] = (),
) -> dict[str, Any]:
    """PREREG 第 5.2 节：按指标分别选出"最好的基线"。

    第一层池 = B0/B0phi/B0e；第二层池 = B0/B0phi/B0e/B5 再加 extra_names
    （另一神经网络家族的第一名）。规则：C1_f3/C1_f5/C3 取超出格数最少，C2 取通过组数最多，
    C4 取 z 中位数最小；并列按 TIE_BREAK_ORDER 再按名字字典序。
    """
    if layer not in (1, 2):
        raise ValueError(f"layer must be 1 or 2, got {layer!r}")
    pool = list(FIRST_LAYER_BASELINES if layer == 1 else SECOND_LAYER_BASELINES)
    for name in extra_names or ():
        if not isinstance(name, str) or not name:
            raise ValueError(f"extra_names entries must be non-empty strings, got {name!r}")
        if name not in pool:
            pool.append(name)

    by_name = _record_map(list(records or ()), what="records")
    compacts = {name: _compact_record(by_name[name]) for name in pool if name in by_name}
    result: dict[str, Any] = {
        "layer": layer,
        "pool": pool,
        "metrics": {},
        "names": {},
        "values": {},
        "ties": [],
        "missing": [],
        "missing_baselines": [name for name in pool if name not in by_name],
        "pool_records": compacts,
    }

    for metric, _section, _field, direction in _METRIC_SPECS:
        candidates: list[tuple[str, int | float]] = []
        skipped: list[str] = []
        for name in pool:
            compact = compacts.get(name)
            if compact is None:
                continue
            value = _as_number(compact.get(metric))
            if value is None:
                skipped.append(name)
                continue
            candidates.append((name, value))

        entry: dict[str, Any] = {"metric": metric, "direction": direction, "skipped": skipped}
        if not candidates:
            entry.update(
                {
                    "name": None,
                    "value": None,
                    "tied": [],
                    "tie_broken": False,
                    "candidates": {},
                    "missing": True,
                    "reason": "no candidate provides this metric",
                }
            )
            result["missing"].append(
                {"metric": metric, "reason": entry["reason"], "skipped": skipped}
            )
        else:
            values = [value for _name, value in candidates]
            target = min(values) if direction == "min" else max(values)
            tied = sorted((name for name, value in candidates if value == target), key=_name_priority)
            entry.update(
                {
                    "name": tied[0],
                    "value": target,
                    "tied": tied,
                    "tie_broken": len(tied) > 1,
                    "candidates": dict(candidates),
                    "missing": False,
                }
            )
            if len(tied) > 1:
                result["ties"].append({"metric": metric, "names": tied, "value": target})

        result["metrics"][metric] = entry
        result["names"][metric] = entry["name"]
        result["values"][metric] = entry["value"]

    return result


def _best_entry(best: Mapping[str, Any], metric: str) -> Mapping[str, Any]:
    if not isinstance(best, Mapping):
        raise TypeError("best must be the mapping returned by best_baselines()")
    metrics = best.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("best mapping has no 'metrics' entry; use best_baselines()")
    entry = metrics.get(metric)
    if not isinstance(entry, Mapping):
        raise ValueError(f"best mapping has no metric {metric!r}")
    return entry


def best_baseline_name(best: Mapping[str, Any], metric: str) -> str | None:
    """取某指标选出的最好基线名字（缺失时 None）。"""
    name = _best_entry(best, metric).get("name")
    return name if isinstance(name, str) else None


def best_baseline_value(best: Mapping[str, Any], metric: str) -> int | float | None:
    """取某指标选出的最好基线数值（缺失时 None）。"""
    return _as_number(_best_entry(best, metric).get("value"))


# --------------------------------------------------------------------------
# C5 比较
# --------------------------------------------------------------------------
def _compare(value: Any, threshold: Any, comparator: str) -> tuple[bool, bool]:
    """返回 (是否通过, 是否缺数据)。"""
    left = _as_number(value)
    right = _as_number(threshold)
    if left is None or right is None:
        return (False, True)
    if comparator == "<=":
        return (left <= right, False)
    if comparator == ">=":
        return (left >= right, False)
    if comparator == "==":
        return (left == right, False)
    raise ValueError(f"unknown comparator {comparator!r}")


def _c5_checks(
    candidate_c5: Mapping[str, Mapping[str, Any]] | None,
    baseline_lookup: Mapping[str, Mapping[str, Any] | None],
    records: Sequence[str],
    *,
    baseline_label: str,
) -> dict[str, Any]:
    per_record: dict[str, Any] = {}
    values: dict[str, Any] = {}
    missing: list[str] = []
    for record_name in records:
        candidate_row = (candidate_c5 or {}).get(record_name)
        baseline_row = (baseline_lookup or {}).get(record_name)
        values[record_name] = dict(candidate_row) if isinstance(candidate_row, Mapping) else None
        row: dict[str, Any] = {"checks": {}, "pass": True, "missing": []}
        if not isinstance(candidate_row, Mapping):
            row["missing"].append("candidate")
            missing.append(f"candidate:{record_name}")
        if not isinstance(baseline_row, Mapping):
            row["missing"].append(baseline_label)
            missing.append(f"{baseline_label}:{record_name}")
        row["pass"] = not row["missing"]
        for field, comparator in _C5_FIELDS:
            value = candidate_row.get(field) if isinstance(candidate_row, Mapping) else None
            threshold = baseline_row.get(field) if isinstance(baseline_row, Mapping) else None
            ok, is_missing = _compare(value, threshold, comparator)
            check = {
                "value": value,
                "baseline": threshold,
                "comparator": comparator,
                "pass": bool(ok),
            }
            if is_missing:
                check["missing"] = True
            row["checks"][field] = check
            row["pass"] = row["pass"] and bool(ok)
        per_record[record_name] = row
    return {
        "records": list(records),
        "baseline": baseline_label,
        "per_record": per_record,
        "values": values,
        "missing": missing,
        "pass": bool(records) and all(row["pass"] for row in per_record.values()),
    }


def _c5_layer1(record: Mapping[str, Any], b0_record: Mapping[str, Any] | None) -> dict[str, Any]:
    candidate_c5 = _c5_normalized(record)
    b0_c5 = _c5_normalized(b0_record) if isinstance(b0_record, Mapping) else None
    lookup = {
        record_name: (b0_c5.get(record_name) if isinstance(b0_c5, Mapping) else None)
        for record_name in C5_LAYER1_RECORDS
    }
    return _c5_checks(candidate_c5, lookup, C5_LAYER1_RECORDS, baseline_label="B0")


def _c5_layer2(record: Mapping[str, Any], best: Mapping[str, Any]) -> dict[str, Any]:
    candidate_c5 = _c5_normalized(record)
    pool_records = best.get("pool_records")
    if not isinstance(pool_records, Mapping):
        pool_records = {}
    lookup: dict[str, dict[str, Any]] = {}
    labels: dict[str, str | None] = {}
    for record_name in C5_LAYER2_RECORDS:
        row: dict[str, Any] = {}
        for field, metric in (
            ("C1_f3", "C1_f3"),
            ("C1_f5", "C1_f5"),
            ("C2_pass", "C2"),
            ("C3_exceed", "C3"),
            ("C4_z_median", "C4"),
        ):
            baseline_name = _best_entry(best, metric).get("name")
            labels[field] = baseline_name if isinstance(baseline_name, str) else None
            compact = pool_records.get(baseline_name) if isinstance(baseline_name, str) else None
            baseline_c5 = compact.get("C5") if isinstance(compact, Mapping) else None
            baseline_row = baseline_c5.get(record_name) if isinstance(baseline_c5, Mapping) else None
            row[field] = (
                baseline_row.get(field) if isinstance(baseline_row, Mapping) else None
            )
        lookup[record_name] = row
    result = _c5_checks(
        candidate_c5, lookup, C5_LAYER2_RECORDS, baseline_label="layer2-best"
    )
    result["baseline_names"] = labels
    return result


# --------------------------------------------------------------------------
# 第 6.1 节 第一层
# --------------------------------------------------------------------------
def _layer1_evaluate(
    record: Mapping[str, Any],
    best: Mapping[str, Any],
    b0_record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    for metric, section, field in (
        ("C1_f3", "C1", "n_cells_exceed_f3"),
        ("C1_f5", "C1", "n_cells_exceed_f5"),
    ):
        base = _best_entry(best, metric)
        base_name = base.get("name")
        base_value = _as_number(base.get("value"))
        value = _num(record, section, field)
        check: dict[str, Any] = {
            "value": value,
            "threshold": None,
            "comparator": "<=",
            "pass": False,
            "baseline": base_name,
            "baseline_value": base_value,
        }
        if base_value is None:
            check["missing"] = "baseline"
        elif value is None:
            check["missing"] = "candidate"
        else:
            budget = c1_budget(base_value)
            check["threshold"] = budget
            check["pass"] = c1_pass(value, base_value)
        checks[metric] = check

    groups_pass = _num(record, "C2", "n_groups_pass")
    groups_total = _num(record, "C2", "n_groups")
    checks["C2"] = {
        "value": groups_pass,
        "threshold": C2_LAYER1_MIN_PASS,
        "comparator": ">=",
        "pass": groups_pass is not None and groups_pass >= C2_LAYER1_MIN_PASS,
        "n_groups": groups_total,
    }
    if groups_total is not None and groups_total != C2_N_GROUPS:
        checks["C2"]["note"] = (
            f"n_groups={_fmt_count(groups_total)}; PREREG fixed 8 = 4 |eta| bins x 2 charges"
        )
    if groups_pass is None:
        checks["C2"]["missing"] = "candidate"

    base3 = _best_entry(best, "C3")
    base3_name = base3.get("name")
    base3_value = _as_number(base3.get("value"))
    exceed3 = _num(record, "C3", "n_cells_exceed")
    check3: dict[str, Any] = {
        "value": exceed3,
        "threshold": None,
        "comparator": "<=",
        "pass": False,
        "baseline": base3_name,
        "baseline_value": base3_value,
        "n_cells": _num(record, "C3", "n_cells"),
    }
    if base3_value is None:
        check3["missing"] = "baseline"
    elif exceed3 is None:
        check3["missing"] = "candidate"
    else:
        check3["threshold"] = base3_value + C3_LAYER1_SLACK
        check3["pass"] = exceed3 <= check3["threshold"]
    checks["C3"] = check3

    z_median = _num(record, "C4", "z_median")
    checks["C4"] = {
        "value": z_median,
        "threshold": C4_LAYER1_Z_MEDIAN_MAX,
        "comparator": "<=",
        "pass": z_median is not None and z_median <= C4_LAYER1_Z_MEDIAN_MAX,
    }
    if z_median is None:
        checks["C4"]["missing"] = "candidate"

    c5 = _c5_layer1(record, b0_record)
    checks["C5"] = {
        "value": c5["values"],
        "threshold": "no worse than B0 on 12355/12356/12357",
        "comparator": "no worse than B0",
        "baseline": "B0",
        "records": list(C5_LAYER1_RECORDS),
        "pass": bool(c5["pass"]),
        "per_record": c5["per_record"],
        "missing": c5["missing"],
    }
    if c5["missing"]:
        checks["C5"]["missing"] = c5["missing"]

    speed = _speed(record)
    checks["C6"] = {
        "value": speed,
        "threshold": {
            "cpu_mu_per_s": C6_CPU_MIN_MU_PER_S,
            "gpu_mu_per_s": C6_GPU_MIN_MU_PER_S,
        },
        "comparator": ">=",
        "pass": c6_pass(speed),
    }
    if speed is None:
        checks["C6"]["missing"] = "candidate"

    conditions = {
        "C1": bool(checks["C1_f3"]["pass"] and checks["C1_f5"]["pass"]),
        "C2": bool(checks["C2"]["pass"]),
        "C3": bool(checks["C3"]["pass"]),
        "C4": bool(checks["C4"]["pass"]),
        "C5": bool(checks["C5"]["pass"]),
        "C6": bool(checks["C6"]["pass"]),
    }
    return {"checks": checks, "conditions": conditions, "C5": c5}


def _layer1_fallback(best: Mapping[str, Any]) -> dict[str, Any]:
    """第 6.1 节 "不明显"回退：满足 C3、C6 的第一层最好基线中取 C4 中位数最小者。"""
    metrics = best.get("metrics") if isinstance(best.get("metrics"), Mapping) else {}
    pool_records = best.get("pool_records") if isinstance(best.get("pool_records"), Mapping) else {}
    best_c3 = _as_number(metrics["C3"].get("value")) if isinstance(metrics.get("C3"), Mapping) else None

    metric_best_names: list[str] = []
    for metric in ("C1_f3", "C1_f5", "C2", "C3", "C4"):
        entry = metrics.get(metric) if isinstance(metrics, Mapping) else None
        name = entry.get("name") if isinstance(entry, Mapping) else None
        if isinstance(name, str) and name not in metric_best_names:
            metric_best_names.append(name)
    ordered = sorted(metric_best_names, key=_name_priority)

    def _qualified(names: Sequence[str]) -> list[str]:
        out: list[str] = []
        for name in names:
            compact = pool_records.get(name)
            if not isinstance(compact, Mapping):
                continue
            if compact.get("externally_eliminated"):
                continue
            exceed = _as_number(compact.get("C3"))
            if best_c3 is None or exceed is None or exceed > best_c3 + C3_LAYER1_SLACK:
                continue
            if not bool(compact.get("C6_pass")):
                continue
            out.append(name)
        return out

    candidates = _qualified(ordered)
    pool_used = "metric_best"
    if not candidates:
        candidates = _qualified(sorted((str(name) for name in pool_records), key=_name_priority))
        pool_used = "first_layer_pool" if candidates else "none"
    if not candidates:
        return {
            "name": None,
            "pool_used": "none",
            "candidates": [],
            "reason": "no first-layer baseline satisfies C3 and C6",
        }

    def _fallback_sort_key(name: str) -> tuple[float, int, str]:
        compact = pool_records.get(name) or {}
        return (
            _inf(compact.get("C4")),
            _name_priority(name)[0],
            str(name),
        )

    chosen = min(candidates, key=_fallback_sort_key)
    compact = pool_records.get(chosen) or {}
    return {
        "name": chosen,
        "pool_used": pool_used,
        "candidates": candidates,
        "c4_z_median": compact.get("C4"),
        "reason": (
            "PREREG_G2 6.1 not-obvious fallback: first-layer best baseline satisfying C3 and C6, "
            "smallest C4 z median"
        ),
    }


def first_layer(
    candidate: Mapping[str, Any],
    best: Mapping[str, Any],
    *,
    b0_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """PREREG 第 6.1 节 第一层判定（C1 f3/f5、C2、C3、C4、C5 对 B0、C6）。

    best 是 best_baselines(..., layer=1) 的返回值；b0_record 用于 C5 的 B0 对照
    （缺省时 C5 判不通过）。
    """
    record = _as_record(candidate)
    name = _record_name(record)
    info = _layer1_evaluate(record, best, b0_record)
    checks = info["checks"]
    conditions = info["conditions"]

    externally_eliminated = bool(record.get("eliminated"))
    eliminated = bool(
        externally_eliminated or not conditions["C3"] or not conditions["C6"]
    )
    if eliminated:
        verdict = VERDICT_UNUSABLE
    elif all(conditions[key] for key in ("C1", "C2", "C3", "C4", "C5", "C6")):
        verdict = VERDICT_PASS
    else:
        verdict = VERDICT_NOT_OBVIOUS

    failed = [key for key, check in checks.items() if not check["pass"]]
    failed_conditions = [key for key in ("C1", "C2", "C3", "C4", "C5", "C6") if not conditions[key]]
    notes: list[str] = []
    if externally_eliminated:
        notes.append("record['eliminated']=True: 外部标记已淘汰（第二段复用），first_layer 判 unusable。")
    if not conditions["C3"] or not conditions["C6"]:
        notes.append("PREREG_G2 6.1 不可用：C3 或 C6 不满足 -> 该配置淘汰（第 5.5 节），不参加家族排序。")
    if verdict == VERDICT_NOT_OBVIOUS:
        notes.append(
            "PREREG_G2 6.1 不明显：交付第一层最好的基线中满足 C3、C6 的那一个"
            "（多个取 C4 中位数最小者）；论文重心转向贡献 2-4。"
        )

    fallback = _layer1_fallback(best) if verdict == VERDICT_NOT_OBVIOUS else None

    return {
        "name": name,
        "layer": 1,
        "verdict": verdict,
        "checks": checks,
        "conditions": conditions,
        "n_pass": sum(1 for key in LAYER1_CONDITIONS if conditions[key]),
        "failed": failed,
        "failed_conditions": failed_conditions,
        "eliminated": eliminated,
        "externally_eliminated": externally_eliminated,
        "C5": info["C5"],
        "fallback": fallback,
        "record": record,
        "notes": notes,
    }


# --------------------------------------------------------------------------
# 第 6.2 节 第二层
# --------------------------------------------------------------------------
def _dominance_check(value: Any, baseline: Any, comparator: str) -> dict[str, Any]:
    mine = _as_number(value)
    theirs = _as_number(baseline)
    check: dict[str, Any] = {
        "value": value,
        "baseline": baseline,
        "comparator": comparator,
        "status": "checked",
        "pass": False,
    }
    if mine is None:
        check["status"] = "missing_candidate"
        return check
    if theirs is None:
        check["status"] = "skipped"
        check["pass"] = True
        return check
    ok, _missing = _compare(mine, theirs, comparator)
    check["pass"] = bool(ok)
    return check


def _c6_dominance(mine: Any, baseline: Any) -> dict[str, Any]:
    if not isinstance(mine, Mapping) or not isinstance(baseline, Mapping):
        return {"status": "skipped", "pass": True, "fields": {}}
    fields: dict[str, Any] = {}
    ok_all = True
    for field in ("cpu_mu_per_s", "gpu_mu_per_s"):
        my_value = _as_number(mine.get(field))
        base_value = _as_number(baseline.get(field))
        if my_value is None:
            fields[field] = {"status": "missing_candidate", "pass": False}
            ok_all = False
            continue
        if base_value is None:
            fields[field] = {"status": "skipped", "pass": True}
            continue
        passed = my_value >= base_value
        fields[field] = {
            "value": my_value,
            "baseline": base_value,
            "comparator": ">=",
            "status": "checked",
            "pass": bool(passed),
        }
        ok_all = ok_all and bool(passed)
    return {"status": "checked", "pass": bool(ok_all), "fields": fields}


def _seed_of_item(seed: Any) -> Any:
    if isinstance(seed, bool):
        return int(seed)
    if isinstance(seed, numbers.Integral):
        return int(seed)
    text = str(seed).strip()
    if text.lstrip("+-").isdigit():
        return int(text)
    return text


def _verdict_flag(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Integral):
        return 1 if int(value) != 0 else 0
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return 1 if value != 0 else 0
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "pass", "passed", "sota", "true", "stable", "yes"}:
            return 1
        if token in {"0", "fail", "failed", "not_sota", "not-sota", "false", "unstable", "no"}:
            return 0
        return None
    return None


def seed_stability(
    verdicts: Mapping[Any, Any] | Sequence[Any],
    *,
    required_seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """三个种子的层二判定是否一致；不一致返回散布与 verdict='unstable'。

    verdicts 可以是 {seed: 0/1} 或列表（按 required_seeds 顺序取种子号）。
    缺任一种子 -> complete=False、stable=False（无法证明稳定）。
    """
    if isinstance(verdicts, Mapping):
        raw = {_seed_of_item(seed): value for seed, value in verdicts.items()}
    elif isinstance(verdicts, Sequence) and not isinstance(verdicts, (str, bytes, bytearray)):
        raw = {}
        for index, value in enumerate(verdicts):
            key = required_seeds[index] if index < len(required_seeds) else index
            raw[key] = value
    else:
        raise TypeError(
            f"verdicts must be a mapping or a sequence, got {type(verdicts).__name__}"
        )

    normalized = {seed: _verdict_flag(value) for seed, value in raw.items()}
    unparsable = [seed for seed, flag in normalized.items() if flag is None]
    missing = [seed for seed in required_seeds if seed not in raw]
    distinct = sorted({flag for flag in normalized.values() if flag is not None})
    unanimous = len(distinct) == 1 and not unparsable
    complete = not missing
    stable = bool(complete and unanimous)
    spread = None
    if len(distinct) >= 2:
        low, high = distinct[0], distinct[-1]
        spread = {"min": low, "max": high, "range": high - low}
    note = (
        "三个种子判定一致" if stable else "种子判定不一致或种子不全，层二判不稳定（PREREG_G2 6.2）"
    )
    return {
        "raw": raw,
        "values": normalized,
        "n": len(raw),
        "required_seeds": list(required_seeds),
        "missing_seeds": missing,
        "unparsable": unparsable,
        "complete": complete,
        "stable": stable,
        "verdict": "stable" if stable else "unstable",
        "distinct": distinct,
        "spread": spread,
        "note": note,
    }


def _resolve_candidate(
    candidate: Mapping[str, Any], first_layer_verdict: str | None
) -> tuple[Mapping[str, Any], str | None]:
    record = _as_record(candidate)
    deduced: Any = None
    if _is_layer1_result(candidate):
        deduced = candidate.get("verdict")
    elif isinstance(candidate, Mapping):
        deduced = candidate.get("first_layer_verdict")
    verdict = first_layer_verdict if first_layer_verdict is not None else deduced
    if verdict is None:
        raise ValueError(
            "second_layer() needs the layer-1 verdict: pass a first_layer() result "
            "or first_layer_verdict='pass'"
        )
    return record, str(verdict)


def second_layer(
    candidate: Mapping[str, Any],
    baselines: Sequence[Mapping[str, Any]],
    *,
    seed_verdicts: Mapping[Any, Any] | Sequence[Any],
    best: Mapping[str, Any] | None = None,
    first_layer_verdict: str | None = None,
    enforce_c6_dominance: bool | None = None,
) -> dict[str, Any]:
    """PREREG 第 6.2 节 第二层判定（SOTA）。

    baselines 为全部基线（含 B5）与另一神经网络家族的第一名；
    seed_verdicts 为三种子（20261106/20261107/20261108）的层二通过标志。
    层一未通过或未提供层一结论 -> ValueError。
    """
    record, layer1_verdict = _resolve_candidate(candidate, first_layer_verdict)
    if layer1_verdict != VERDICT_PASS:
        raise ValueError(
            "second_layer() must not be called when layer 1 did not pass "
            f"(verdict={layer1_verdict!r}); PREREG_G2 6.2 requires the first layer to pass"
        )
    name = _record_name(record)
    enforce_c6 = C6_DOMINANCE_ENFORCED if enforce_c6_dominance is None else bool(enforce_c6_dominance)

    baseline_records = [_as_record(entry) for entry in (baselines or ())]
    baseline_by_name = _record_map(baseline_records, what="baselines")
    best_mapping = best if best is not None else best_baselines(baseline_records, layer=2)

    absolute: dict[str, Any] = {}
    c1_f3 = _num(record, "C1", "n_cells_exceed_f3")
    c1_f5 = _num(record, "C1", "n_cells_exceed_f5")
    groups_pass = _num(record, "C2", "n_groups_pass")
    groups_total = _num(record, "C2", "n_groups")
    exceed3 = _num(record, "C3", "n_cells_exceed")
    n_cells3 = _num(record, "C3", "n_cells")
    z_median = _num(record, "C4", "z_median")
    z_max = _z_max_abs(record)
    speed = _speed(record)

    absolute["C1_f3"] = {
        "value": c1_f3,
        "threshold": C1_LAYER2_MAX_EXCEED,
        "comparator": "<=",
        "pass": c1_f3 is not None and c1_f3 <= C1_LAYER2_MAX_EXCEED,
    }
    absolute["C1_f5"] = {
        "value": c1_f5,
        "threshold": C1_LAYER2_MAX_EXCEED,
        "comparator": "<=",
        "pass": c1_f5 is not None and c1_f5 <= C1_LAYER2_MAX_EXCEED,
    }
    absolute["C2"] = {
        "value": groups_pass,
        "threshold": C2_LAYER2_MIN_PASS,
        "comparator": ">=",
        "pass": groups_pass is not None and groups_pass >= C2_LAYER2_MIN_PASS,
        "n_groups": groups_total,
    }
    absolute["C3"] = {
        "value": exceed3,
        "threshold": C3_LAYER2_MAX_EXCEED,
        "comparator": "<=",
        "n_cells": n_cells3,
        "pass": exceed3 is not None and exceed3 <= C3_LAYER2_MAX_EXCEED,
    }
    absolute["C4_median"] = {
        "value": z_median,
        "threshold": C4_LAYER2_Z_MEDIAN_MAX,
        "comparator": "<=",
        "pass": z_median is not None and z_median <= C4_LAYER2_Z_MEDIAN_MAX,
    }
    absolute["C4_max"] = {
        "value": z_max,
        "threshold": C4_LAYER2_Z_MAX_MAX,
        "comparator": "<=",
        "pass": z_max is not None and z_max <= C4_LAYER2_Z_MAX_MAX,
        "source": "z_max_abs" if _num(record, "C4", "z_max_abs") is not None else "abs(z_max)",
    }
    absolute["C6"] = {
        "value": speed,
        "threshold": {
            "cpu_mu_per_s": C6_CPU_MIN_MU_PER_S,
            "gpu_mu_per_s": C6_GPU_MIN_MU_PER_S,
        },
        "comparator": ">=",
        "pass": c6_pass(speed),
    }

    compact = _compact_record(record)
    comparisons: dict[str, Any] = {}
    dominance_failures: list[dict[str, Any]] = []
    for baseline_name, baseline_record in baseline_by_name.items():
        baseline_compact = _compact_record(baseline_record)
        metrics: dict[str, Any] = {}
        for metric, comparator in (
            ("C1_f3", "<="),
            ("C1_f5", "<="),
            ("C2", ">="),
            ("C3", "<="),
            ("C4", "<="),
        ):
            check = _dominance_check(compact.get(metric), baseline_compact.get(metric), comparator)
            metrics[metric] = check
            if check["status"] == "checked" and not check["pass"]:
                dominance_failures.append({"baseline": baseline_name, "metric": metric})
        c6_check = _c6_dominance(compact.get("C6"), baseline_compact.get("C6"))
        metrics["C6"] = c6_check
        if enforce_c6 and not c6_check["pass"]:
            dominance_failures.append({"baseline": baseline_name, "metric": "C6"})
        comparisons[baseline_name] = {
            "metrics": metrics,
            "pass": all(check["pass"] for check in metrics.values()),
        }
    dominance_pass = not dominance_failures

    c5 = _c5_layer2(record, best_mapping)
    seeds = seed_stability(seed_verdicts)

    absolute_pass = all(check["pass"] for check in absolute.values())
    all_metrics_pass = bool(absolute_pass and dominance_pass and c5["pass"])
    if not seeds["stable"]:
        verdict = VERDICT_UNSTABLE
    elif all_metrics_pass:
        verdict = VERDICT_SOTA
    else:
        verdict = VERDICT_NOT_SOTA

    failed: list[str] = [key for key, check in absolute.items() if not check["pass"]]
    failed.extend(f"dominance:{item['baseline']}:{item['metric']}" for item in dominance_failures)
    if not c5["pass"]:
        failed.append("C5")
    if not seeds["stable"]:
        failed.append("seeds")

    notes: list[str] = []
    if verdict == VERDICT_SOTA:
        notes.append(
            "PREREG_G2 6.2 SOTA：绝对阈值、对全部基线（含 B5 与另一家族第一名）的不劣性、"
            "C5 与种子稳定性全部满足。"
        )
    elif verdict == VERDICT_NOT_SOTA:
        notes.append(
            "PREREG_G2 6.2 非 SOTA：交付的仍是入选的 K_sim（层一已通过）；"
            "论文只说'优于基线'，不说 state-of-the-art。"
        )
    else:
        notes.append(
            "PREREG_G2 6.2 不稳定：三种子判定不一致或种子不全，第二层不通过；"
            "报告需写三种子的指标散布。"
        )

    return {
        "name": name,
        "layer": 2,
        "verdict": verdict,
        "first_layer_verdict": layer1_verdict,
        "absolute": absolute,
        "relative": {
            "baselines": list(baseline_by_name),
            "comparisons": comparisons,
            "failures": dominance_failures,
            "pass": dominance_pass,
            "enforce_c6_dominance": enforce_c6,
        },
        "C5": {
            "pass": bool(c5["pass"]),
            "records": list(C5_LAYER2_RECORDS),
            "per_record": c5["per_record"],
            "baseline_names": c5.get("baseline_names", {}),
            "missing": c5["missing"],
        },
        "seeds": seeds,
        "failed": failed,
        "best_baselines": {
            "names": dict(best_mapping.get("names") or {}),
            "values": dict(best_mapping.get("values") or {}),
        },
        "record": record,
        "notes": notes,
    }


# --------------------------------------------------------------------------
# 第 5.3 / 5.4 节 家族排序与 K_sim
# --------------------------------------------------------------------------
def _entry_sort_tuple(entry: Mapping[str, Any]) -> tuple[float, float, float, float, str]:
    key = entry.get("key") if isinstance(entry.get("key"), Mapping) else {}
    return (
        -float(key.get("n_pass") or 0),
        _inf(key.get("c4_z_median")),
        _inf(key.get("c1_exceed_total")),
        _inf(key.get("n_params")),
        str(entry.get("name") or ""),
    )


def _bare_sort_tuple(entry: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return _entry_sort_tuple(entry)[:-1]


def rank_family(
    records: Sequence[Mapping[str, Any]],
    *,
    best: Mapping[str, Any] | None = None,
    b0_record: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """PREREG 第 5.3 节：家族内排序。

    每个元素可以是 first_layer() 的结果，也可以是原始 record（此时必须给 best）。
    排序键：第一层通过条件数（C1/C2/C3/C4/C6 五项）越多越好 -> C4 z 中位数越小 ->
    C1 超出格数（f3+f5）越少 -> 参数量越少 -> 名字字典序。
    被淘汰（C3/C6 不满足或 record['eliminated']）的配置不进入结果。
    """
    entries: list[dict[str, Any]] = []
    for item in records or ():
        if _is_layer1_result(item):
            record = item["record"]
            conditions = item["conditions"]
            n_pass = item.get("n_pass")
            if n_pass is None:
                n_pass = sum(1 for key in LAYER1_CONDITIONS if conditions[key])
        else:
            record = _as_record(item)
            if best is None:
                raise ValueError(
                    "rank_family() needs either first_layer() results or a best_baselines() "
                    "mapping ('best') for raw records"
                )
            info = _layer1_evaluate(record, best, b0_record)
            conditions = info["conditions"]
            n_pass = sum(1 for key in LAYER1_CONDITIONS if conditions[key])

        if record.get("eliminated") or not conditions.get("C3") or not conditions.get("C6"):
            continue

        f3 = _num(record, "C1", "n_cells_exceed_f3")
        f5 = _num(record, "C1", "n_cells_exceed_f5")
        c1_total = None if f3 is None or f5 is None else f3 + f5
        params = _as_number(record.get("params"))
        if params is not None and params < 0:
            params = None
        z_median = _num(record, "C4", "z_median")
        entry = {
            "name": _record_name(record),
            "n_pass": int(n_pass),
            "key": {
                "n_pass": int(n_pass),
                "c4_z_median": z_median,
                "c1_exceed_total": c1_total,
                "n_params": params,
            },
        }
        entry["_sort"] = _entry_sort_tuple(entry)
        entry["_bare"] = _bare_sort_tuple(entry)
        entries.append(entry)

    entries.sort(key=lambda item: item["_sort"])
    ranked: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        peers = [other["name"] for other in entries if other["_bare"] == entry["_bare"]]
        ranked.append(
            {
                "rank": index + 1,
                "name": entry["name"],
                "n_pass": entry["n_pass"],
                "key": entry["key"],
                "tied_with": [name for name in peers if name != entry["name"]],
                "tie_break": "name" if len(peers) > 1 else None,
            }
        )
    return ranked


def _decision_entry_name(entry: Mapping[str, Any]) -> str:
    name = entry.get("name")
    if isinstance(name, str) and name:
        return name
    return _record_name(_as_record(entry))


def select_k_sim(
    cnf_records: Sequence[Mapping[str, Any]],
    cfm_records: Sequence[Mapping[str, Any]],
    *,
    baselines: Sequence[Mapping[str, Any]] | None = None,
    best: Mapping[str, Any] | None = None,
    b0_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """PREREG 第 5.3/5.4/5.6 节：家族第一名与入选 K_sim。

    两个参数都是 first_layer() 结果序列（或原始 record + best）。
    某家族全淘汰时另一家族第一名入选且第二层不比较该家族；两家族全淘汰时
    第一层判 "unusable" 并（若给了 baselines）交付满足 C3、C6 的最好基线。
    """
    cnf_input = list(cnf_records or ())
    cfm_input = list(cfm_records or ())
    if not cnf_input and not cfm_input:
        raise ValueError("select_k_sim() needs at least one candidate record")

    ranked_cnf = rank_family(cnf_input, best=best, b0_record=b0_record)
    ranked_cfm = rank_family(cfm_input, best=best, b0_record=b0_record)

    def _summarize(
        ranked: Sequence[Mapping[str, Any]], inputs: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        ranked_names = [entry["name"] for entry in ranked]
        input_names = [_decision_entry_name(entry) for entry in inputs]
        eliminated = [name for name in input_names if name not in set(ranked_names)]
        return {
            "ranked": ranked_names,
            "first": ranked_names[0] if ranked_names else None,
            "eliminated": eliminated,
            "n_inputs": len(input_names),
        }

    cnf = _summarize(ranked_cnf, cnf_input)
    cfm = _summarize(ranked_cfm, cfm_input)
    families_fully_eliminated = [
        family
        for family, summary, inputs in (
            ("cnf", cnf, cnf_input),
            ("cfm", cfm, cfm_input),
        )
        if inputs and not summary["ranked"]
    ]

    notes: list[str] = []
    delivery: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    k_sim: str | None = None
    other_family: str | None = None
    selected_family: str | None = None
    layer1_verdict: str | None = None

    if cnf["first"] is None and cfm["first"] is None:
        layer1_verdict = VERDICT_UNUSABLE
        notes.append(
            "PREREG_G2 5.6：两个神经网络家族全部淘汰（C3/C6 不满足），"
            "第一层判'不可用'，交付最好的基线。"
        )
        if baselines:
            best_layer1 = best_baselines(baselines, layer=1)
            fallback = _layer1_fallback(best_layer1)
            delivery = {
                "kind": "baseline",
                "name": fallback.get("name"),
                "fallback": fallback,
                "best_baseline_names": dict(best_layer1.get("names") or {}),
            }
        else:
            notes.append("未提供 baselines，无法给出基线交付（delivery=None）。")
    elif cnf["first"] is None or cfm["first"] is None:
        if cfm["first"] is not None:
            selected_family = "cfm"
            k_sim = cfm["first"]
        else:
            selected_family = "cnf"
            k_sim = cnf["first"]
        eliminated_family = "cnf" if selected_family == "cfm" else "cfm"
        eliminated_summary = cnf if eliminated_family == "cnf" else cfm
        delivery = {"kind": "k_sim", "name": k_sim, "selected_family": selected_family}
        if eliminated_summary["n_inputs"] == 0:
            notes.append(
                f"PREREG_G2 5.6：家族 {eliminated_family} 没有候选记录；"
                f"另一家族第一名 {k_sim} 入选 K_sim。"
            )
        else:
            notes.append(
                f"PREREG_G2 5.6：家族 {eliminated_family} 因 C3 / C6 不满足而全部淘汰"
                f"（{', '.join(eliminated_summary['eliminated']) or 'n/a'}）；"
                f"另一家族第一名 {k_sim} 即入选 K_sim，第二层不比较该家族。"
            )
    else:
        first_cnf = ranked_cnf[0]
        first_cfm = ranked_cfm[0]
        cnf_key = _entry_sort_tuple(first_cnf)
        cfm_key = _entry_sort_tuple(first_cfm)
        if cnf_key <= cfm_key:
            winner, loser, selected_family = first_cnf, first_cfm, "cnf"
            loser_family = "cfm"
        else:
            winner, loser, selected_family = first_cfm, first_cnf, "cfm"
            loser_family = "cnf"
        k_sim = winner["name"]
        other_family = loser["name"]
        delivery = {"kind": "k_sim", "name": k_sim, "selected_family": selected_family}
        comparison = {
            "winner": {"name": winner["name"], "family": selected_family, "key": winner["key"]},
            "loser": {"name": loser["name"], "family": loser_family, "key": loser["key"]},
            "tie_broken": cnf_key[:4] == cfm_key[:4],
            "rule": "PREREG_G2 5.3: n_pass, C4 z median, C1 exceed total, n_params, name",
        }
        notes.append(
            f"PREREG_G2 5.4：两家族第一名 {winner['name']}（{selected_family}）与 "
            f"{loser['name']}（{loser_family}）按同一排序规则取第一 -> K_sim = {k_sim}；"
            f"{other_family} 作为第二层的'另一神经网络家族'对照。"
        )

    return {
        "k_sim": k_sim,
        "other_family": other_family,
        "selected_family": selected_family,
        "cnf": cnf,
        "cfm": cfm,
        "families_fully_eliminated": families_fully_eliminated,
        "layer1_verdict": layer1_verdict,
        "delivery": delivery,
        "comparison": comparison,
        "notes": notes,
    }
