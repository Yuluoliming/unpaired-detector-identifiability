#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""D4 覆盖矩阵汇总。

只读 D1/D3 已经算好的 4x5 网格 JSON，生成两份产物：
  data_inventory/coverage_matrix.md   人读：口径 + 逐样本 4x5 表 + 汇总表 + 两个专门结论 + 不可得清单
  data_inventory/raw/D4_matrix.json   机器可读：每样本 counts / 来源字段路径 / 是否外推 / scale

运行（在仓库根目录）：
  py -3.10 code/d4_matrix.py

不联网、不读 ROOT/h5、不修改 raw/ 下已有文件；除 generated_at 时间戳外输出确定。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(r"D:\otus_program_data\otus_fastsim\data_inventory\raw")
MD_OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory") / "coverage_matrix.md"
JSON_OUT = RAW / "D4_matrix.json"

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
N_ETA = len(ETA_EDGES) - 1  # 4 行
N_PT = len(PT_EDGES) - 1    # 5 列
N_CELL = N_ETA * N_PT
GE = 10_000


# ----------------------------------------------------------------------------- 基础工具
def load_raw(name: str) -> dict:
    path = RAW / name
    if not path.is_file():
        raise SystemExit(f"[fatal] 缺少输入 {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def counts_of(node: dict, tag: str) -> list:
    if "counts" not in node:
        raise SystemExit(f"[fatal] {tag}: 节点无 counts")
    counts = [[int(v) for v in row] for row in node["counts"]]
    if len(counts) != N_ETA or any(len(r) != N_PT for r in counts):
        raise SystemExit(f"[fatal] {tag}: counts 形状不是 {N_ETA}x{N_PT}")
    return counts


def add_cells(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def flat(counts):
    return [v for row in counts for v in row]


def outside_abseta(node: dict):
    for key in ("n_outside_abseta", "abseta_overflow"):
        if key in node:
            return int(node[key])
    return None


def fnum(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s if s else "0"


def rng(pair) -> str:
    if not pair:
        return "—"
    return f"{fnum(float(pair[0]))}–{fnum(float(pair[1]))}"


def cells_gt0(counts) -> int:
    return sum(1 for v in flat(counts) if v > 0)


def cells_ge(counts, thr=GE) -> int:
    return sum(1 for v in flat(counts) if v >= thr)


def pack(ident, label, origin, counts, *, raw_name, field_path, rows,
         events_total=None, events_read=None, is_extrapolated=False, scale=None,
         scale_in_json=None, prefix=None, pt_range=None, abseta_range=None,
         underflow=0, overflow=0, no_abseta=None, components=None, note=None,
         source_text=None):
    total = sum(flat(counts))
    ge_cells = [[i, j, counts[i][j]] for i in range(N_ETA) for j in range(N_PT)
                if counts[i][j] >= GE]
    rec = {
        "id": ident,
        "label": label,
        "origin": origin,
        "source_json": f"D:/otus_program_data/otus_fastsim/data_inventory/raw/{raw_name}",
        "field_path": field_path,
        "source_note": source_text,
        "is_extrapolated": bool(is_extrapolated),
        "extrapolation": None,
        "rows": rows,
        "events_total": events_total,
        "events_read": events_read,
        "cells": counts,
        "sum_in_grid": total,
        "n_cells_nonzero": cells_gt0(counts),
        "n_cells_ge_1e4": len(ge_cells),
        "cells_ge_1e4": ge_cells,
        "row_sums": [sum(r) for r in counts],
        "col_sums": [sum(counts[i][j] for i in range(N_ETA)) for j in range(N_PT)],
        "pt_range_gev": pt_range,
        "abseta_range": abseta_range,
        "underflow_pt": underflow,
        "overflow_pt": overflow,
        "outside_abseta": no_abseta,
        "measured_prefix": prefix,
        "components": components,
        "note": note,
    }
    if is_extrapolated:
        rec["extrapolation"] = {
            "scale": scale,
            "scale_in_json": scale_in_json,
            "formula": f"{events_total} / {events_read}" if events_total and events_read else None,
            "assumption": "前 events_read 个事例与全样本在 (|eta|, pT) 上同分布；未做触发/选择修正",
        }
    return rec


def build_d3(spec) -> dict:
    rid = spec["record"]
    raw_name = f"D3_record{rid}_scan.json"
    d = load_raw(raw_name)
    cells = d["cells_genmatched"]
    prefix_counts = counts_of(cells, raw_name)
    prefix_metrics = {
        "events_read": d.get("events_read"),
        "cells": prefix_counts,
        "sum_in_grid": sum(flat(prefix_counts)),
        "n_cells_nonzero": cells_gt0(prefix_counts),
        "n_cells_ge_1e4": cells_ge(prefix_counts),
        "pt_range_gev": cells.get("pt_range"),
        "underflow_pt": int(cells.get("underflow_pt") or 0),
        "overflow_pt": int(cells.get("overflow_pt") or 0),
        "outside_abseta": outside_abseta(cells),
    }
    common = dict(
        ident=spec["ident"],
        label=f"record {rid} — {spec['name']}",
        origin=spec["origin"],
        rows=d.get("num_entries"),
        events_total=d.get("num_entries"),
        events_read=d.get("events_read"),
        underflow=int(cells.get("underflow_pt") or 0),
        overflow=int(cells.get("overflow_pt") or 0),
        no_abseta=outside_abseta(cells),
        pt_range=cells.get("pt_range"),
        abseta_range=cells.get("abseta_range"),
        source_text=spec.get("source_text"),
    )
    if spec["kind"] == "cms-local":
        return pack(raw_name=raw_name, field_path="cells_genmatched.counts",
                    counts=prefix_counts, prefix=None, **common)
    # 远程前缀 + 外推
    ext = d.get("cells_genmatched_extrapolated")
    if not ext:
        raise SystemExit(f"[fatal] {raw_name}: 缺 cells_genmatched_extrapolated")
    counts = counts_of(ext, raw_name + " extrapolated")
    scale = d["num_entries"] / d["events_read"]
    exp_sum = sum(flat(counts))
    diff = exp_sum - prefix_metrics["sum_in_grid"] * scale
    if abs(diff) > 50:
        print(f"[warn] {raw_name}: 外推和与 前缀*scale 差 {diff:.1f}（>50，需人工确认）")
    common["pt_range"] = ext.get("pt_range") or cells.get("pt_range")
    return pack(raw_name=raw_name, field_path="cells_genmatched_extrapolated.counts",
                counts=counts, is_extrapolated=True, scale=scale,
                scale_in_json=ext.get("scale"), prefix=prefix_metrics, **common)


def build_d1_single(spec) -> dict:
    raw_name = spec["raw"]
    d = load_raw(raw_name)
    counts = counts_of(d, raw_name)
    return pack(ident=spec["ident"], label=spec["name"], origin=spec["origin"],
                counts=counts, raw_name=raw_name, field_path="counts",
                rows=d.get("n_rows"), pt_range=d.get("pt_range"),
                abseta_range=d.get("abseta_range"),
                underflow=int(d.get("underflow_pt") or 0),
                overflow=int(d.get("overflow_pt") or 0),
                no_abseta=outside_abseta(d), source_text=spec.get("source_text"))


def build_d1_agg(spec) -> dict:
    comps = []
    total_cells = [[0] * N_PT for _ in range(N_ETA)]
    for cname, cfile in spec["components"]:
        d = load_raw(cfile)
        counts = counts_of(d, cfile)
        total_cells = add_cells(total_cells, counts)
        comps.append(pack(ident=f"{spec['ident']}__{cname}", label=cname,
                          origin=spec["origin"], counts=counts, raw_name=cfile,
                          field_path="counts", rows=d.get("n_rows"),
                          pt_range=d.get("pt_range"),
                          abseta_range=d.get("abseta_range"),
                          underflow=int(d.get("underflow_pt") or 0),
                          overflow=int(d.get("overflow_pt") or 0),
                          no_abseta=outside_abseta(d)))
    pt_lo = min(float(c["pt_range_gev"][0]) for c in comps)
    pt_hi = max(float(c["pt_range_gev"][1]) for c in comps)
    eta_lo = min(float(c["abseta_range"][0]) for c in comps)
    eta_hi = max(float(c["abseta_range"][1]) for c in comps)
    under = sum(c["underflow_pt"] for c in comps)
    over = sum(c["overflow_pt"] for c in comps)
    no_abseta = sum(c["outside_abseta"] or 0 for c in comps)
    return pack(ident=spec["ident"], label=spec["name"], origin=spec["origin"],
                counts=total_cells,
                raw_name=spec["pattern"],
                field_path="counts（三份逐格相加）",
                rows=sum(c["rows"] for c in comps),
                pt_range=[pt_lo, pt_hi], abseta_range=[eta_lo, eta_hi],
                underflow=under, overflow=over, no_abseta=no_abseta,
                components=comps, note=spec.get("note"),
                source_text=spec.get("source_text"))


# ----------------------------------------------------------------------------- 输入清单
D3_SPECS = [
    dict(record=12351, ident="rec12351", name="GluGluToHToTauTau", kind="cms-local",
         origin="CMS 2012 开放数据·约化 NanoAOD·本地全量"),
    dict(record=12352, ident="rec12352", name="VBF_HToTauTau", kind="cms-local",
         origin="CMS 2012 开放数据·约化 NanoAOD·本地全量"),
    dict(record=12353, ident="rec12353", name="DYJetsToLL", kind="cms-local",
         origin="CMS 2012 开放数据·约化 NanoAOD·本地全量"),
    dict(record=12354, ident="rec12354", name="TTbar", kind="cms-prefix",
         origin="CMS 2012 开放数据·约化 NanoAOD·远程前缀[外推]"),
    dict(record=12355, ident="rec12355", name="W1JetsToLNu", kind="cms-prefix",
         origin="CMS 2012 开放数据·约化 NanoAOD·远程前缀[外推]"),
    dict(record=12356, ident="rec12356", name="W2JetsToLNu", kind="cms-prefix",
         origin="CMS 2012 开放数据·约化 NanoAOD·远程前缀[外推]"),
    dict(record=12357, ident="rec12357", name="W3JetsToLNu", kind="cms-prefix",
         origin="CMS 2012 开放数据·约化 NanoAOD·远程前缀[外推]"),
]

D1_SPECS = [
    dict(ident="dy_pairs_1m", name="DYJetsToLL_pairs_1m", kind="single",
         raw="D1_cells_DYJetsToLL_pairs_1m.json",
         origin="record 12353 派生·1,000,000 对·D1 口径"),
    dict(ident="jpsi_reco", name="jpsi_reco", kind="single",
         raw="D1_cells_jpsi_reco.json",
         origin="简化响应模型·MG5+Pythia·200,000 对",
         note="truth_m 恒为 3.0969 GeV；非 CMS、非 Delphes"),
]

PILOT_COMPS = [
    ("jpsi", "D1_cells_delphes_pilot_pairs_jpsi.json"),
    ("upsilon1s", "D1_cells_delphes_pilot_pairs_upsilon1s.json"),
    ("z", "D1_cells_delphes_pilot_pairs_z.json"),
]
CALIB_COMPS = [
    ("jpsi", "D1_cells_delphes_pairs_calib_jpsi.json"),
    ("upsilon1s", "D1_cells_delphes_pairs_calib_upsilon1s.json"),
    ("z", "D1_cells_delphes_pairs_calib_z.json"),
]

PILOT_SPEC = dict(ident="delphes_pilot", name="delphes_pilot_pairs",
                  kind="agg", origin="三份相加·MG5+Pythia8+Delphes 3.5.1·非 CMS",
                  components=PILOT_COMPS,
                  pattern="D1_cells_delphes_pilot_pairs_{jpsi,upsilon1s,z}.json",
                  note="同一 h5 的 jpsi/upsilon1s/z 行子集；replay_*/misspec_* 不计入")
CALIB_SPEC = dict(ident="delphes_calib", name="delphes_pairs_calib",
                  kind="agg", origin="三份相加·MG5+Pythia8+Delphes 3.5.1·非 CMS",
                  components=CALIB_COMPS,
                  pattern="D1_cells_delphes_pairs_calib_{jpsi,upsilon1s,z}.json",
                  note="同一 h5 的 jpsi/upsilon1s/z 行子集；misspec_* 不计入")

# 对照 / 复现堆栈：不进合计，§6 单列
EXCLUDED = [
    dict(name="replay_jpsi", raw="D1_cells_delphes_pilot_pairs_replay_jpsi.json",
         rows=64000, kind="replay", purpose="truth 复制 ×64 的复现堆栈（1,000 行 × 64 replica）"),
    dict(name="replay_upsilon1s", raw="D1_cells_delphes_pilot_pairs_replay_upsilon1s.json",
         rows=64000, kind="replay", purpose="同上"),
    dict(name="replay_z", raw="D1_cells_delphes_pilot_pairs_replay_z.json",
         rows=64000, kind="replay", purpose="同上"),
    dict(name="misspec_jpsi（pilot）", raw="D1_cells_delphes_pilot_pairs_misspec_jpsi.json",
         rows=10000, kind="misspec", purpose="错误卡对照"),
    dict(name="misspec_z（pilot）", raw="D1_cells_delphes_pilot_pairs_misspec_z.json",
         rows=10000, kind="misspec", purpose="错误卡对照"),
    dict(name="calib_misspec_jpsi", raw="D1_cells_delphes_pairs_calib_misspec_jpsi.json",
         rows=2500, kind="misspec", purpose="错误卡对照"),
    dict(name="calib_misspec_z", raw="D1_cells_delphes_pairs_calib_misspec_z.json",
         rows=2500, kind="misspec", purpose="错误卡对照"),
]


# ----------------------------------------------------------------------------- md 片段
def md_grid(counts) -> list:
    head = "| η 区间 \\ pT (GeV) | 3.5–5 | 5–8 | 8–15 | 15–40 | 40–200 |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: |"
    lines = [head, sep]
    for i in range(N_ETA):
        vals = []
        for j in range(N_PT):
            v = counts[i][j]
            s = f"{v:,}"
            vals.append(f"**{s}**" if v >= GE else s)
        lines.append(f"| {fnum(ETA_EDGES[i])}–{fnum(ETA_EDGES[i + 1])} | " + " | ".join(vals) + " |")
    return lines


def ge_cell_text(rec) -> str:
    n = rec["n_cells_ge_1e4"]
    if n == 0:
        return "无"
    if n <= 6:
        vals = "、".join(f"{v:,}" for _, _, v in rec["cells_ge_1e4"])
        return f"{n} 个（{vals}）"
    lo = min(v for _, _, v in rec["cells_ge_1e4"])
    hi = max(v for _, _, v in rec["cells_ge_1e4"])
    return f"{n} 个（{lo:,}–{hi:,}）"


def metrics_paragraph(rec) -> str:
    parts = [
        f"网格内 **{rec['sum_in_grid']:,}** μ",
        f"非空 {rec['n_cells_nonzero']}/{N_CELL} 格",
        f"≥10⁴ 的格 {ge_cell_text(rec)}",
        f"μ pT 极值 {rng(rec['pt_range_gev'])} GeV、|η| 极值 {rng(rec['abseta_range'])}（字段直录）",
        "网格外（三类可重叠，不求和）："
        f"pT<3.5 {rec['underflow_pt']:,}、pT≥200 {rec['overflow_pt']:,}、"
        f"|η|≥2.4 {rec['outside_abseta'] if rec['outside_abseta'] is not None else 0:,}",
    ]
    text = "；".join(parts) + "。"
    if rec.get("components"):
        comp_txt = "、".join(f"{c['label']} {c['sum_in_grid']:,}" for c in rec["components"])
        nz = "／".join(f"{c['n_cells_nonzero']}/{N_CELL}" for c in rec["components"])
        ge = "／".join(str(c["n_cells_ge_1e4"]) for c in rec["components"])
        text += (f"三份分量（{comp_txt} μ；各自非空 {nz}、≥10⁴ {ge} 格）**逐格相加 = 上表**。")
    if rec["is_extrapolated"]:
        ex = rec["extrapolation"]
        pre = rec["measured_prefix"]
        text += (f"[外推] scale = {ex['formula']} = {ex['scale']:.6f}"
                 f"（JSON 字段记作 {ex['scale_in_json']}）；未外推的实测前缀（{pre['events_read']:,} 事例）："
                 f"网格内 {pre['sum_in_grid']:,} μ、非空 {pre['n_cells_nonzero']}/{N_CELL}、"
                 f"≥10⁴ 的格 {pre['n_cells_ge_1e4']} 个。")
    text += f"来源 `{rec['source_json']}` → `{rec['field_path']}`"
    if rec.get("rows"):
        text += f"；行/事例 {rec['rows']:,}"
    text += "。"
    if rec.get("note"):
        text += f"注：{rec['note']}。"
    return text


def sample_block(rec, heading_no) -> list:
    return [f"### {heading_no} {rec['label']}（{rec['origin']}）", "",
            *md_grid(rec["cells"]), "", metrics_paragraph(rec)]


def range_cell(rec) -> str:
    tag = "†" if str(rec["id"]).startswith("rec") else ""
    return f"{rng(rec['pt_range_gev'])}{tag} | {rng(rec['abseta_range'])}{tag}"


# ----------------------------------------------------------------------------- 组装
def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    samples = []
    for spec in D3_SPECS:
        samples.append(build_d3(spec))
    samples.append(build_d1_single(D1_SPECS[0]))
    samples.append(build_d1_agg(PILOT_SPEC))
    samples.append(build_d1_agg(CALIB_SPEC))
    samples.append(build_d1_single(D1_SPECS[1]))

    by_id = {s["id"]: s for s in samples}

    # ---- 对照 / 复现堆栈
    excluded = []
    for spec in EXCLUDED:
        d = load_raw(spec["raw"])
        counts = counts_of(d, spec["raw"])
        excluded.append({
            "id": spec["name"], "kind": spec["kind"], "purpose": spec["purpose"],
            "source_json": f"D:/otus_program_data/otus_fastsim/data_inventory/raw/{spec['raw']}",
            "field_path": "counts",
            "rows": spec["rows"],
            "cells": counts,
            "sum_in_grid": sum(flat(counts)),
            "n_cells_nonzero": cells_gt0(counts),
            "n_cells_ge_1e4": cells_ge(counts),
            "pt_range_gev": d.get("pt_range"),
            "abseta_range": d.get("abseta_range"),
            "underflow_pt": int(d.get("underflow_pt") or 0),
            "overflow_pt": int(d.get("overflow_pt") or 0),
            "included_in_physical_total": False,
        })

    # ---- 闭合校验
    checks = []
    for rid in (12351, 12352, 12353):
        d = load_raw(f"D3_record{rid}_scan.json")
        s = sum(flat(counts_of(d["cells_genmatched"], str(rid))))
        checks.append({
            "name": f"{rid}_cells_vs_n_in_grid",
            "ok": s == int(d["cells_genmatched"]["n_in_grid"]),
            "detail": f"逐格和 {s:,} vs n_in_grid {int(d['cells_genmatched']['n_in_grid']):,}",
        })
    dy = load_raw("D1_cells_DYJetsToLL_pairs_1m.json")
    dy_sum = sum(flat(counts_of(dy, "dy")))
    dy_total = dy_sum + int(dy["underflow_pt"]) + int(dy["overflow_pt"]) + int(dy.get("abseta_overflow", 0))
    both = int(dy["match_status_counts"].get("both", dy["match_status_counts"].get("0", 0)))
    checks.append({
        "name": "dy_pairs_1m_2x_both",
        "ok": dy_total == 2 * both,
        "detail": f"格内 {dy_sum:,} + under {int(dy['underflow_pt'])} + over {int(dy['overflow_pt'])} = "
                  f"{dy_total:,} vs 2×both {2 * both:,}",
    })
    pilot = by_id["delphes_pilot"]
    pilot_comp_sum = sum(c["sum_in_grid"] for c in pilot["components"])
    checks.append({
        "name": "pilot_components_add_up",
        "ok": pilot_comp_sum == pilot["sum_in_grid"],
        "detail": f"三份和 {pilot_comp_sum:,} vs 合计 {pilot['sum_in_grid']:,}",
    })
    calib = by_id["delphes_calib"]
    calib_comp_sum = sum(c["sum_in_grid"] for c in calib["components"])
    checks.append({
        "name": "calib_components_add_up",
        "ok": calib_comp_sum == calib["sum_in_grid"],
        "detail": f"三份和 {calib_comp_sum:,} vs 合计 {calib['sum_in_grid']:,}",
    })
    for rid in (12354, 12355, 12356, 12357):
        s = by_id[f"rec{rid}"]
        pre = s["measured_prefix"]
        diff = s["sum_in_grid"] - pre["sum_in_grid"] * s["extrapolation"]["scale"]
        checks.append({
            "name": f"{rid}_extrapolation_closure",
            "ok": abs(diff) <= 50,
            "detail": f"外推和 {s['sum_in_grid']:,} - 前缀和×scale = {diff:.1f}",
        })
    all_ok = all(c["ok"] for c in checks)
    print(f"[check] 闭合校验 {sum(c['ok'] for c in checks)}/{len(checks)} 通过")
    for c in checks:
        if not c["ok"]:
            print(f"  [FAIL] {c['name']}: {c['detail']}")

    # ---- 结论所需切片
    def cols(rec, idx):
        return [rec["cells"][i][j] for i in range(N_ETA) for j in idx]

    low_idx = (0, 1, 2)     # 3.5–15 GeV
    high_idx = (4,)         # 40–200 GeV
    low = {s["id"]: dict(sum=sum(cols(s, low_idx)),
                         n_ge=sum(1 for v in cols(s, low_idx) if v >= GE),
                         mx=max(cols(s, low_idx)),
                         mn=min(v for v in cols(s, low_idx) if v > 0) if any(cols(s, low_idx)) else 0)
           for s in samples}
    high = {s["id"]: dict(sum=s["col_sums"][4],
                          n_ge=sum(1 for i in range(N_ETA) if s["cells"][i][4] >= GE),
                          mx=max(s["cells"][i][4] for i in range(N_ETA)),
                          mn=min(s["cells"][i][4] for i in range(N_ETA)))
            for s in samples}

    # 外推样本低 pT 区最小值（用于结论文字）
    prefix_low_min = min(low[f"rec{rid}"]["mn"] for rid in (12354, 12355, 12356, 12357))

    # 统计 CMS 全模拟里 3.5–15 GeV 12 格全 ≥10⁴ 的样本
    cms_full = [f"rec{rid}" for rid in (12351, 12352, 12353)]
    low_all_ge = [i for i in cms_full if low[i]["n_ge"] == 12]

    # jpsi_reco 低 pT 区明细
    jr = by_id["jpsi_reco"]
    jr_low = cols(jr, low_idx)
    jr_low_ge = sorted(v for v in jr_low if v >= GE)
    jr_low_lt = sorted(v for v in jr_low if 0 < v < GE)

    # Delphes 低质量分量的低 pT 占比
    pilot_jpsi = pilot["components"][0]
    pilot_ups = pilot["components"][1]
    jpsi_low = sum(pilot_jpsi["cells"][i][j] for i in range(N_ETA) for j in (0, 1, 2))
    ups_low = sum(pilot_ups["cells"][i][j] for i in range(N_ETA) for j in (0, 1, 2))
    jpsi_low_pct = 100.0 * jpsi_low / pilot_jpsi["sum_in_grid"]
    ups_low_pct = 100.0 * ups_low / pilot_ups["sum_in_grid"]
    ups_high = [pilot_ups["cells"][i][4] for i in range(N_ETA)]
    jpsi_high = [pilot_jpsi["cells"][i][4] for i in range(N_ETA)]

    # ---- md
    md = []
    md.append("# D4 覆盖矩阵：配对 gen-reco 样本的 4×5 (|η|, pT) 计数")
    md.append("")
    md.append("本文件由 `code/d4_matrix.py` 从 `data_inventory/raw/` 已有的网格 JSON 汇总生成（重跑命令见 §7），"
              "不重读 ROOT/h5、不联网。所有格值为 **gen-matched μ 数**，单位是 μ（不是对、不是事例）。")
    md.append("")
    md.append("- 参与矩阵的物理样本 **11 个**：CMS 2012 开放数据 7 个（record 12351–12357）、其派生 1 个（pairs_1m）、"
              "Delphes 快速模拟 2 套（pilot 合计 / calib 合计）、简化响应模型 1 个（jpsi_reco）。")
    md.append("- 对照与复现堆栈 **7 组**（`replay_*` 3 组、`misspec_*` 4 组）**不计入任何合计**，§6 单列。")
    md.append("- 不参与矩阵：12361–12364（无 GenPart）、377 条 2012 AODSIM（未下载）、`cms7744_reco.h5`（gen 不可读），见 §5。")
    md.append("- 机器可读全量：`data_inventory/raw/D4_matrix.json`（每样本含 `cells`、`source_json`、`field_path`、"
              "`is_extrapolated`、`extrapolation.scale`、`cells_ge_1e4`）。")
    md.append("- 顺序：按来源分组、组内按 record 号升序；不按质量打分或排序。")
    md.append("")

    # §1 口径
    md.append("## 1. 口径")
    md.append("")
    md.append("### 1.1 网格与索引")
    md.append("")
    md.append("| 轴 | 边界 | 格数 |")
    md.append("| --- | --- | ---:")
    md.append("| \\|η\\| | 0 / 0.6 / 1.2 / 1.8 / 2.4 | 4 行 |")
    md.append("| pT (GeV) | 3.5 / 5 / 8 / 15 / 40 / 200 | 5 列 |")
    md.append("")
    md.append("- 索引 `counts[eta_bin][pt_bin]`：**先 η 后 pT，不转置**；D1 与 D3 的 JSON 方向一致。")
    md.append("- 区间左闭右开：第 i 行取 `eta_edges[i] <= |η| < eta_edges[i+1]`；第 j 列取 "
              "`pt_edges[j] <= pT < pt_edges[j+1]`，末列上界写 200（`pT >= 200` 记 overflow）。")
    md.append("- 网格外单列、不入格：`underflow_pt`（pT<3.5）、`overflow_pt`（pT≥200）、`outside_abseta`（|η|≥2.4）。"
              "三类**可重叠**（同一 μ 可同时 <3.5 GeV 且 |η|≥2.4），故不求和、也不能与总 μ 数相减。")
    md.append("- 一个 μ 只落一格；表内整数为 0 表示该格没有 gen-matched μ（不是缺测）。表内**加粗 = 该格 ≥10⁴**。")
    md.append("")
    md.append("### 1.2 gen-matched 定义")
    md.append("")
    md.append("- D3（NanoAOD 系，record 12351–12357）：逐 μ 取 `Muon_genPartIdx >= 0`，源字段 "
              "`cells_genmatched`（D3 扫描脚本按此定义写出）。")
    md.append("- D1（h5/npz 系，pairs_1m / pilot / calib / jpsi_reco）：取 `match_status` 的 both-matched "
              "（`match_status == 0`），见 `data_inventory/raw/D1_local_scan_notes.md`；与上式在"
              "「该 μ 能对上生成级 μ」这一语义上等价。")
    md.append("- 粒度差异（一句，避免误读）：D3 是**逐 μ 索引**判定（12353 的 `frac_muon_genmatched` = 1.0000，"
              "19,299,080/19,299,080），D1 的 `match_status` 是**对级**判定（还要求同一 gen 双 μ 电荷一致、ΔR<0.1，"
              "`DYJetsToLL_pairs_1m` 的 both 占 166,649/1,000,000 = 16.7%）。因此两类样本可以逐格比覆盖，"
              "但不能把「格内 μ 数」按行数直接换算成事例数。")
    md.append("- 范围字段：`pt_range`/`abseta_range` 是该样本 gen-matched μ 的 `Muon_pt`/`Muon_eta` 极值。"
              "D3 侧（record 12351–12357）这几个上界含文件里的异常条目（如 12351 的 172,058.56 GeV、|η| 7.524；"
              "12353 的 661,219.19 GeV、|η| 13.409），与 8 TeV 样本的物理范围不符 [推断：数据异常条目]；"
              "它们只进 overflow/outside 计数，不影响格值。D1 侧的 pairs_1m / pilot / calib 已由 D1 笔记核实（|η| ≤2.400）；"
              "`jpsi_reco` 的 6.922 同理来自生成端 `truth_eta`（见 `D1_local_scan_notes.md:179`），不按异常条目处理。"
              "汇总表里 D3 行的范围带 `†`，只作字段直录。")
    md.append("")
    md.append("### 1.3 聚合规则")
    md.append("")
    md.append("- `delphes_pilot_pairs`、`delphes_pairs_calib` 的 cells 按共振峰拆成 jpsi / upsilon1s / z 三个分量"
              "（同一 h5 的不同行子集）；**物理样本合计 = 三份逐格相加**，不是按事例重选。"
              "三分量的网格内合计写在 §2 对应样本的指标行，完整 4×5 在 `D4_matrix.json → samples[*].components`。")
    md.append("- `replay_*`（truth 复制 ×64 的复现堆栈）与 `misspec_*`（错误卡对照）**不进合计**，§6 单列并注明用途。")
    md.append("- 网格内合计只统计 4×5 格内的 μ；`underflow_pt` / `overflow_pt` / `outside_abseta` 单列，不计入合计。")
    md.append("")
    md.append("### 1.4 外推")
    md.append("")
    md.append("- 12354–12357 是远程只读的**前 2,000,000 事例**（`partial=true`，`events_read=2000000`），取 "
              "`cells_genmatched_extrapolated`，表格标 **[外推]** 并写 scale：`scale = num_entries / events_read`。")
    md.append("- 外推假设：这 2,000,000 事例的 (|η|, pT) 分布与全样本同分布；未做任何触发/选择修正。"
              "外推只放大格内计数，不改变格子归属。")
    md.append("- 同时给出未外推的 `cells_genmatched` 作为「实测前缀」附注（见各样本指标行）。")
    md.append("- 12351/12352/12353 是本地全量（`partial=false`），用 `cells_genmatched`，**不标外推**。")
    md.append("")
    md.append("### 1.5 溯源与校验")
    md.append("")
    md.append("- 每个数字给「文件 + JSON 字段路径」；汇总行可用 `D4_matrix.json` 的 `samples[*].cells` 复核。")
    md.append("- 脚本内置闭合校验 " + f"{sum(c['ok'] for c in checks)}/{len(checks)} 通过：" +
              "12351/12352/12353 逐格和 = `n_in_grid`；pairs_1m 格内+under+over = 2×both；"
              "pilot/calib 三份逐格相加 = 合计；12354–12357 外推和 = 前缀和×scale（容差 ≤50）。")
    if not all_ok:
        md.append("- **有校验未通过**，见脚本 stdout 与 `D4_matrix.json → checks`。")
    md.append("")

    # §2 逐样本
    md.append("## 2. 逐样本 4×5 表")
    md.append("")
    order = ["rec12351", "rec12352", "rec12353", "rec12354", "rec12355", "rec12356",
             "rec12357", "dy_pairs_1m", "delphes_pilot", "delphes_calib", "jpsi_reco"]
    for n, sid in enumerate(order, start=1):
        rec = by_id[sid]
        md += sample_block(rec, f"2.{n}")
        md.append("")

    # §3 汇总
    md.append("## 3. 汇总表")
    md.append("")
    md.append("| 样本 | 来源 | 是否外推 | 网格内 gen-matched μ | 非空格 | ≥10⁴ 格 | pT 范围 (GeV) | \\|η\\| 范围 |")
    md.append("| --- | --- | --- | ---: | ---: | ---: | --- | --- |")
    short = {
        "rec12351": "12351 GluGluToHToTauTau", "rec12352": "12352 VBF_HToTauTau",
        "rec12353": "12353 DYJetsToLL", "rec12354": "12354 TTbar",
        "rec12355": "12355 W1JetsToLNu", "rec12356": "12356 W2JetsToLNu",
        "rec12357": "12357 W3JetsToLNu", "dy_pairs_1m": "pairs_1m（12353 派生）",
        "delphes_pilot": "pilot（三份相加）", "delphes_calib": "calib（三份相加）",
        "jpsi_reco": "jpsi_reco",
    }
    src = {
        "rec12351": "CMS 开放数据·本地全量", "rec12352": "CMS 开放数据·本地全量",
        "rec12353": "CMS 开放数据·本地全量", "rec12354": "CMS 开放数据·前缀[外推]",
        "rec12355": "CMS 开放数据·前缀[外推]", "rec12356": "CMS 开放数据·前缀[外推]",
        "rec12357": "CMS 开放数据·前缀[外推]", "dy_pairs_1m": "12353 的 1M 对派生",
        "delphes_pilot": "MG5+Pythia8+Delphes 3.5.1", "delphes_calib": "MG5+Pythia8+Delphes 3.5.1",
        "jpsi_reco": "简化响应模型",
    }
    for sid in order:
        rec = by_id[sid]
        if rec["is_extrapolated"]:
            flag = f"是（{rec['extrapolation']['scale']:.6f}）"
        elif sid in ("dy_pairs_1m", "delphes_pilot", "delphes_calib", "jpsi_reco"):
            flag = "否"
        else:
            flag = "否（全量）"
        md.append(f"| {short[sid]} | {src[sid]} | {flag} | {rec['sum_in_grid']:,} | "
                  f"{rec['n_cells_nonzero']}/{N_CELL} | {rec['n_cells_ge_1e4']} | "
                  f"{range_cell(rec)} |")
    md.append("")
    md.append("分母 20 = 4 行 × 5 列。「非空格」指格值 >0；「≥10⁴ 格」指格值 ≥10,000。"
              "`†` = 该行范围含异常条目，只作字段直录（见 §1.2 末条）。")
    md.append("")

    # §4 结论
    md.append("## 4. 两个专门结论")
    md.append("")
    md.append("### 4.1 pT 3.5–15 GeV 低 pT 区：有没有配对样本")
    md.append("")
    md.append("**结论**：有配对样本；但若把问题限定为「J/ψ、Υ 一类低质量共振的 CMS 官方全模拟配对样本」，"
              "本轮数据里是 **0 个**。低 pT 覆盖来自 CMS 开放数据的 DYJetsToLL（12353）、H→ττ（12351/12352）"
              "与远程前缀样本（12354–12357，[外推]）；低质量共振只有非 CMS 的快速模拟"
              "（Delphes pilot/calib 的 jpsi、upsilon1s 分量）和简化响应模型（jpsi_reco）。")
    md.append("")
    md.append("数字依据（3.5–15 GeV = 第 1–3 列，共 12 格）：")
    md.append("")
    r53 = by_id["rec12353"]
    md.append(f"- 12353：{low['rec12353']['sum']:,} μ（该区最小格 {low['rec12353']['mn']:,}、最大格 "
              f"{low['rec12353']['mx']:,}），12 格全部 ≥10⁴；占其网格内 {r53['sum_in_grid']:,} 的 "
              f"{100.0 * low['rec12353']['sum'] / r53['sum_in_grid']:.1f}%。")
    md.append(f"- 12351：{low['rec12351']['sum']:,} μ，12 格中 {low['rec12351']['n_ge']} 格 ≥10⁴"
              f"（最大格 {low['rec12351']['mx']:,}）；12352：{low['rec12352']['sum']:,} μ，"
              f"{low['rec12352']['n_ge']} 格 ≥10⁴（最大格 {low['rec12352']['mx']:,}）。"
              "两者低 pT 计数来自 τ→μνν 的软 μ，不是共振峰。")
    md.append(f"- pairs_1m（12353 的 1M 对派生）：3.5–15 GeV 只有 {low['dy_pairs_1m']['sum']:,} μ，"
              f"{low['dy_pairs_1m']['n_ge']}/12 格 ≥10⁴（最大格 {low['dy_pairs_1m']['mx']:,}）——"
              "该参考派生集由高 pT 双 μ 主导，不能当低 pT 覆盖用。")
    md.append(f"- 12354–12357（[外推]）：四者 12 格全部 ≥10⁴，最小格 {prefix_low_min:,}（外推后）。")
    md.append(f"- Delphes 低质量分量：pilot 的 jpsi 分量 {pilot_jpsi['sum_in_grid']:,} μ 中 "
              f"{jpsi_low:,}（{jpsi_low_pct:.1f}%）在 3.5–15 GeV，12 格最大 {max(cols(pilot_jpsi, low_idx)):,}；"
              f"upsilon1s 分量 {ups_low:,}/{pilot_ups['sum_in_grid']:,}（{ups_low_pct:.1f}%），"
              f"12 格最大 {max(cols(pilot_ups, low_idx)):,}；calib 同区最大格 "
              f"{max(max(cols(c, low_idx)) for c in calib['components']):,}。均 <10⁴。")
    md.append(f"- jpsi_reco（非 CMS）：3.5–15 GeV 的 12 格中 {low['jpsi_reco']['n_ge']} 格 ≥10⁴"
              f"（{'、'.join(f'{v:,}' for v in jr_low_ge)}），其余 {len(jr_low_lt)} 格 "
              f"{min(jr_low_lt):,}–{max(jr_low_lt):,}；`underflow_pt` = {jr['underflow_pt']:,}"
              f"（pT<3.5 GeV 未入网格），`pt_range` 上界 {fnum(jr['pt_range_gev'][1])} GeV。")
    md.append("- CMS 侧的低质量共振候选只有 1 条 2012 AODSIM：record 7752 "
              "`/EtabToPsi2SPhi_8TeV-pythia6-evtgen/Summer12_DR53X-...`（501,328 事例，"
              "`data_inventory/opendata_candidates.csv`）；AODSIM 不在 R2 允许下载的格式内 → 未核实、无网格。"
              "把它计入或不计入，都不改变「本轮没有可核实的 CMS 全模拟 J/ψ、Υ 配对样本」这一结论。")
    md.append("")
    md.append("### 4.2 pT 40–200 GeV：有没有配对样本")
    md.append("")
    md.append("**结论**：有，且不止一个；但 40–200 GeV 的 CMS 全模拟覆盖集中在 DYJetsToLL 线（12353 及其派生），"
              "H→ττ 在该区多为 10³ 量级/格（12352 有 2 格到 10⁴）。")
    md.append("")
    md.append("数字依据（40–200 GeV = 第 5 列，共 4 格）：")
    md.append("")
    md.append(f"- 12353：{high['rec12353']['sum']:,} μ（{high['rec12353']['mn']:,}–{high['rec12353']['mx']:,}/格），"
              f"4/4 格 ≥10⁴，占其网格内 {100.0 * high['rec12353']['sum'] / r53['sum_in_grid']:.1f}%。")
    md.append(f"- 12352：{high['rec12352']['sum']:,} μ，{high['rec12352']['n_ge']}/4 格 ≥10⁴"
              f"（{by_id['rec12352']['cells'][0][4]:,}、{by_id['rec12352']['cells'][1][4]:,}）；"
              f"12351：{high['rec12351']['sum']:,} μ，0/4 格 ≥10⁴（{high['rec12351']['mn']:,}–"
              f"{high['rec12351']['mx']:,}/格）。")
    md.append(f"- 12354 / 12355 / 12356 / 12357（[外推]）："
              + "、".join(f"{high[f'rec{rid}']['sum']:,}" for rid in (12354, 12355, 12356, 12357))
              + f" μ，四者均 4/4 格 ≥10⁴（最小格 {min(high[f'rec{rid}']['mn'] for rid in (12354, 12355, 12356, 12357)):,}）。")
    md.append(f"- pairs_1m：{high['dy_pairs_1m']['sum']:,} μ，4/4 格 ≥10⁴（"
              f"{high['dy_pairs_1m']['mn']:,}–{high['dy_pairs_1m']['mx']:,}/格）；`overflow_pt` = "
              f"{by_id['dy_pairs_1m']['overflow_pt']:,}，`pt_range` 上界 {fnum(by_id['dy_pairs_1m']['pt_range_gev'][1])} GeV。")
    md.append(f"- Delphes：pilot 第 5 列合计 {high['delphes_pilot']['sum']:,} μ（每格 "
              f"{high['delphes_pilot']['mn']:,}–{high['delphes_pilot']['mx']:,}），calib "
              f"{high['delphes_calib']['sum']:,} μ；其中 jpsi 分量 {sum(jpsi_high):,}、upsilon1s 分量 "
              f"{sum(ups_high):,}（逐格 {min(ups_high)}–{max(ups_high)}）。均 <10⁴。")
    md.append(f"- jpsi_reco：第 5 列全 0（4 格均为 0），`pt_range` 上界 {fnum(jr['pt_range_gev'][1])} GeV → "
              "该样本在 40–200 GeV 无覆盖。")
    md.append("")

    # §5 不可得
    md.append("## 5. 不可得 / 前提清单")
    md.append("")
    md.append("1. **377 条 2012 AODSIM 未下载**（`data_inventory/raw/D2_year_filetype_counts.json` → "
              "`\"2012\".aodsim = 377`）。R2 规定不下载 AOD/AODSIM、每 record 最多 1 个文件、合计 ≤3 GB，"
              "故 2012 年 AODSIM 层的 gen 信息在本轮**不可得**——这是覆盖缺口而不是遗漏；其中标题含 "
              "J/ψ/Υ/Psi2S 关键字者只有 record 7752 一条。")
    md.append("2. **[外推] 假设**：12354–12357 只读前 2,000,000 事例，格值 = 前缀计数 × `num_entries/events_read`"
              "（3.211553 / 14.8924 / 15.3469 / 7.6206）；前提是前缀与全样本同分布、且无触发/选择修正。"
              "未做 `partial` 之外的任何外推误差估计。")
    md.append("3. **`cms7744_reco.h5` 的 gen 不可读**（D1 BLOCKED）：属性 "
              "`note=\"generator level is NOT readable in this format (AsVector(reco::GenParticle) is unsplit)\"`，"
              "2,222 对无 gen 列 → 无法进入本矩阵。同时 record 7744 的第二个文件仅 26 B（截断/占位）。")
    md.append("4. **12361–12364 无 GenPart**：实测 32 个 branch（`data_inventory/branches_1236{1,2,3,4}.txt`），"
              "既无 `GenPart_*` 也无 `Muon_genPartIdx`，gen-matched 口径在本格式内无法定义。")
    md.append("5. **非 CMS 来源的前提**：pilot/calib = MG5 3.7.0 + Pythia8 8.317 + Delphes 3.5.1（pin 死的卡），"
              "README 明写 \"This is NOT CMS\"，不得用于定 CMS 幅度；jpsi_reco = 简化响应模型（truth_m 恒 3.0969 GeV）。"
              "这三套的格数只代表各自的快速模拟链。")
    md.append("6. **2012 碰撞数据无 gen-level**（如 DoubleMuParked）：不能进入 gen-matched 矩阵，"
              "本矩阵只覆盖 MC；其 record 号本地未记（只有 DOI 10.7483/OPENDATA.CMS.IQLN.DBT8，见 D1 笔记）。")
    md.append("")

    # §6 对照
    md.append("## 6. 对照与复现堆栈（不计入合计）")
    md.append("")
    md.append("`replay_*`：truth 复制 ×64 的复现堆栈（每组 1,000 行 × 64 replica，展平序 `replica*1000+row`），"
              "用于检查复现/展平链路会不会重复计数；`misspec_*`：错误卡对照（同批输入的 mis-specification 运行），"
              "用于比对错误设定；两者都不代表新增物理统计，故 §2–§4 的合计一律不含它们。")
    md.append("")
    md.append("| 组 | 行数 | 网格内 μ | 非空格 | ≥10⁴ 格 | pT 范围 (GeV) | 来源 |")
    md.append("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for e in excluded:
        md.append(f"| {e['id']} | {e['rows']:,} | {e['sum_in_grid']:,} | {e['n_cells_nonzero']}/{N_CELL} | "
                  f"{e['n_cells_ge_1e4']} | {rng(e['pt_range_gev'])} | "
                  f"`{e['source_json'].replace('data_inventory/raw/', '')}` |")
    md.append("")
    md.append(f"7 组合计 {sum(e['sum_in_grid'] for e in excluded):,} μ（`replay_*` "
              f"{sum(e['sum_in_grid'] for e in excluded if e['kind'] == 'replay'):,}、`misspec_*` "
              f"{sum(e['sum_in_grid'] for e in excluded if e['kind'] == 'misspec'):,}）；完整 4×5 见 "
              "`data_inventory/raw/D4_matrix.json` → `excluded`。")
    md.append("")

    # §7 复现
    md.append("## 7. 复现")
    md.append("")
    md.append("在仓库根目录执行（Windows，解释器 `py -3.10`）：")
    md.append("")
    md.append("```bat")
    md.append("cd C:\\Users\\AhrixMarin\\Desktop\\otus_program\\legacy\\otus_fastsim")
    md.append("py -3.10 code\\d4_matrix.py")
    md.append("```")
    md.append("")
    md.append("脚本只读 `data_inventory/raw/D1_cells_*.json`、`data_inventory/raw/D3_record*_scan.json`，"
              "重写 `data_inventory/coverage_matrix.md` 与 `data_inventory/raw/D4_matrix.json`；"
              "不联网、不装包、不读 ROOT/h5。除 `generated_at` 时间戳外输出确定。")
    md.append("")

    text = "\n".join(md).rstrip() + "\n"

    # ---- 写 md
    MD_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(MD_OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    # ---- 写 json
    payload = {
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/d4_matrix.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator_python": sys.version.split()[0],
        "purpose": "D4 覆盖矩阵：配对 gen-reco 样本的 4x5 (|eta|, pT) gen-matched mu 计数",
        "grid": {
            "eta_edges": ETA_EDGES,
            "pt_edges_gev": PT_EDGES,
            "cells_shape": [N_ETA, N_PT],
            "axis_order": "counts[eta_bin][pt_bin]（先 eta 后 pT，不转置）",
            "bin_rule": "左闭右开；末列 pT<200，pT>=200 记 overflow_pt",
            "count_unit": "gen-matched mu",
        },
        "genmatched_definition": {
            "d3_nanoaod": "Muon_genPartIdx >= 0（cells_genmatched）",
            "d1_h5_npz": "match_status == 0（both-matched；D1_local_scan_notes.md）",
            "note": "D3 为逐 mu 索引判定，D1 为对级判定；逐格可比覆盖，不能按行数换算事例数",
        },
        "aggregation": {
            "delphes_pilot_pairs": "jpsi + upsilon1s + z 三份逐格相加",
            "delphes_pairs_calib": "jpsi + upsilon1s + z 三份逐格相加",
            "excluded_from_all_totals": [e["id"] for e in excluded],
        },
        "extrapolation_rule": {
            "applies_to": [12354, 12355, 12356, 12357],
            "scale": "num_entries / events_read",
            "field": "cells_genmatched_extrapolated",
            "also_recorded": "cells_genmatched（实测前缀）",
            "assumption": "[推断] 前 events_read 个事例与全样本在 (|eta|, pT) 上同分布；未做触发/选择修正",
        },
        "inputs_read": [
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12351_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12352_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12353_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12354_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12355_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12356_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record12357_scan.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_DYJetsToLL_pairs_1m.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pilot_pairs_jpsi.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pilot_pairs_upsilon1s.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pilot_pairs_z.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pairs_calib_jpsi.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pairs_calib_upsilon1s.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_delphes_pairs_calib_z.json",
            "D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_jpsi_reco.json",
        ],
        "samples": samples,
        "excluded": excluded,
        "not_in_matrix": [
            {"id": "12361-12364", "reason": "32 个 branch，无 GenPart_* / Muon_genPartIdx",
             "source": "data_inventory/branches_12361.txt..branches_12364.txt"},
            {"id": "2012 AODSIM (377)", "reason": "R2 不下载 AOD/AODSIM，未下载",
             "source": "D:/otus_program_data/otus_fastsim/data_inventory/raw/D2_year_filetype_counts.json → 2012.aodsim = 377"},
            {"id": "cms7744_reco.h5", "reason": "AsVector(reco::GenParticle) unsplit，gen 不可读（D1 BLOCKED）",
             "source": "data_inventory/local_datasets.csv / D1_local_scan_notes.md"},
        ],
        "conclusions": {
            "pt_3p5_15_gev": {
                "verdict": "有配对样本；CMS 官方全模拟的低质量共振（J/psi、Upsilon）样本为 0 个",
                "cms_all_ge_1e4": low_all_ge,
                "per_sample": {sid: low[sid] for sid in low},
            },
            "pt_40_200_gev": {
                "verdict": "有，且不止一个；CMS 全模拟覆盖集中在 DYJetsToLL 线",
                "per_sample": {sid: high[sid] for sid in high},
            },
        },
        "checks": checks,
        "coverage_matrix_md": str(MD_OUT.relative_to(ROOT)).replace("\\", "/"),
        "coverage_matrix_lines": len(text.splitlines()),
    }
    with open(JSON_OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    print(f"[ok] {MD_OUT.relative_to(ROOT)}  {len(text.splitlines())} 行")
    print(f"[ok] {JSON_OUT.relative_to(ROOT)}  {JSON_OUT.stat().st_size:,} B")
    print(f"[ok] 样本 {len(samples)} 个；对照/复现组 {len(excluded)} 组；校验 {sum(c['ok'] for c in checks)}/{len(checks)}")
    for s in samples:
        print(f"  {s['id']:<14} sum={s['sum_in_grid']:>12,}  ge1e4={s['n_cells_ge_1e4']:>2}/20  "
              f"low3.5-15={sum(s['cells'][i][j] for i in range(N_ETA) for j in (0, 1, 2)):>10,}  "
              f"high40-200={s['col_sums'][4]:>10,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
