#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build FIGURE_INDEX.md, TABLE_INDEX.md and docs/FIG1_STATUS.md from the
per-script source ledgers written by fig1_common.

Inputs : docs/figures/progress_2026-11-07/_sources_*.json  (read)
Outputs: docs/figures/progress_2026-11-07/FIGURE_INDEX.md
         docs/tables/progress_2026-11-07/TABLE_INDEX.md
         docs/FIG1_STATUS.md
No figure or table numbers are invented here: every line comes from a ledger.
"""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict

import fig1_common as f1

CH_TITLES = {
    "1": "第1章 项目概况", "2": "第2章 数据", "3": "第3章 K_sim 与基线",
    "4": "第4章 FSR 与 onia prior", "5": "第5章 嵌入法与锚点",
    "6": "第6章 closure", "7": "第7章 未修正差", "8": "第8章 上游影响",
    "9": "第9章 补充",
}

# expected item ids from the task book (kind, short expected title)
EXPECTED = OrderedDict([
    ("1_01", ("fig", "甘特图")), ("1_02", ("fig", "系统示意图")),
    ("1_03", ("tab", "已完成任务表")), ("1_04", ("tab", "主要决定表")),
    ("2_01", ("tab", "数据集表")), ("2_02", ("fig", "双 mu 质量谱")),
    ("2_03", ("fig", "口径影响柱状图")), ("2_04", ("fig", "TTbar dphi 错配")),
    ("2_05", ("fig", "r_k 中位数随 phi")), ("2_06", ("fig", "Z 峰位 phi 振幅")),
    ("2_07", ("tab", "电荷误判率表")), ("2_08", ("fig", "数据/模拟 Z 峰")),
    ("3_01", ("fig", "truth 残差分布")), ("3_02", ("fig", "phi 结构对比")),
    ("3_03", ("fig", "尾部比例")), ("3_04", ("tab", "基线 val C1-C4 与速度")),
    ("3_05", ("tab", "跨过程表")), ("3_06", ("fig", "测速")),
    ("3_07", ("tab", "G2 判据表")), ("3_08", ("fig", "训练曲线")),
    ("4_01", ("fig", "FSR 对 onia 质量")), ("4_02", ("tab", "FSR 峰位与宽度")),
    ("4_03", ("fig", "N_eff 热图")), ("4_04", ("fig", "K5 pull 三口径")),
    ("4_05", ("fig", "辐射核 x 分布")), ("4_06", ("fig", "1-x 随 onium pT")),
    ("4_07", ("fig", "1-x 对 ln(m^2/m_mu^2)")), ("4_08", ("tab", "辐射核交叉验证")),
    ("4_09", ("fig", "Z 质量线形")),
    ("5_01", ("fig", "嵌入法示意")), ("5_02", ("fig", "拟合示例")),
    ("5_03", ("fig", "新锚点热图")), ("5_04", ("tab", "新旧锚点表")),
    ("5_05", ("fig", "Z 格截断")), ("5_06", ("tab", "嵌入 truth 统计")),
    ("6_01", ("fig", "closure 总结")), ("6_02", ("fig", "Upsilon 宽度随 N_os")),
    ("6_03", ("fig", "C-Z 分解")), ("6_04", ("fig", "G1/G2/G3 叠图")),
    ("6_05", ("tab", "D20 表")),
    ("7_01", ("fig", "未修正差热图")), ("7_02", ("fig", "估计量不对称")),
    ("7_03", ("fig", "FSR 对每格宽度")), ("7_04", ("tab", "未修正差汇总表")),
    ("8_01", ("tab", "FSR 对上游结论影响")),
])


def load_items():
    items = OrderedDict()
    dup = []
    for fn in sorted(os.listdir(f1.FIG_DIR)):
        if not (fn.startswith("_sources_fig1_") and fn.endswith(".json")):
            continue
        path = os.path.join(f1.FIG_DIR, fn)
        if fn == "_sources_fig1_index.json":
            continue
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for iid, rec in data.get("items", {}).items():
            if iid.startswith("0_9"):
                continue
            if iid in items:
                dup.append((iid, items[iid].get("script"), rec.get("script")))
            rec["_mtime"] = os.path.getmtime(path)
            rec["_ledger"] = fn
            items[iid] = rec
    items = OrderedDict(sorted(items.items(), key=lambda kv: kv[0]))
    return items, dup


def chapter_of(iid):
    ch = iid.split("_")[0]
    return CH_TITLES.get(ch, "第%s章" % ch)


def files_of(rec):
    out = []
    for p in rec.get("files", []):
        out.append(p)
    return out


def md_section(iid, rec, kind):
    lines = []
    st = rec.get("status", "done")
    tag = {"done": "完成", "skip": "跳过", "skipped": "跳过",
           "failed": "失败", "fail": "失败"}.get(st, st)
    lines.append("## %s %s" % (iid, rec.get("title_zh") or "(无标题)"))
    lines.append("")
    lines.append("- 建议位置：%s" % (rec.get("ppt") or chapter_of(iid)))
    lines.append("- 类型：%s；状态：**%s**" % ("图" if kind == "fig" else "表", tag))
    if rec.get("status_label"):
        lines.append("- 状态标注：%s" % rec["status_label"])
    if rec.get("revision"):
        lines.append("- 本次修订：%s" % rec["revision"])
    if rec.get("previous"):
        lines.append("- 旧版：%s" % rec["previous"])
    note = (rec.get("note") or "").strip()
    if note:
        lines.append("- 说明：%s" % note)
    if rec.get("extra"):
        lines.append("- 补充：%s" % rec["extra"])
    srcs = rec.get("sources", [])
    if srcs:
        lines.append("- 来源：")
        seen = set()
        for s in srcs:
            key = (s.get("file"), s.get("field"))
            if key in seen:
                continue
            seen.add(key)
            txt = "  - %s" % s.get("file", "?")
            if s.get("field"):
                txt += "：" + s["field"]
            if s.get("note"):
                txt += "（%s）" % s["note"]
            lines.append(txt)
    fl = files_of(rec)
    if fl:
        lines.append("- 文件：%s" % "、".join(fl))
    lines.append("- 脚本：%s（commit %s）" % (rec.get("script", "?"), rec.get("commit", f1.COMMIT)))
    lines.append("")
    return lines


def write_index(kind, fname, title_zh, intro):
    items, _ = load_items()
    sel = OrderedDict((k, v) for k, v in items.items() if v.get("kind") == kind)
    chaps = OrderedDict()
    for iid, rec in sorted(sel.items(), key=lambda kv: kv[0]):
        ch = iid.split("_")[0]
        chaps.setdefault(ch, []).append((iid, rec))

    lines = ["# %s" % title_zh, ""]
    lines.append("> 本文件由 code/fig1_index.py 从各脚本的 source ledger 自动生成，请勿手工编辑。")
    lines.append("> 生成时间戳不写入；数据源见每节“来源”。")
    lines.append("")
    lines.append(intro)
    lines.append("")
    n_done = sum(1 for r in sel.values() if r.get("status", "done") == "done")
    n_skip = sum(1 for r in sel.values() if r.get("status") in ("skip", "skipped"))
    n_fail = sum(1 for r in sel.values() if r.get("status") in ("fail", "failed"))
    lines.append("共 %d 项：完成 %d，跳过 %d，失败 %d。" % (len(sel), n_done, n_skip, n_fail))
    lines.append("")
    miss = []
    for iid, (k, _t) in EXPECTED.items():
        if k == kind and iid not in sel:
            miss.append(iid)
    if miss:
        lines.append("未产出（任务书列出但本包中没有，不含第 9 章补充项）：%s。" % "、".join(miss))
        lines.append("")
    for ch, rows in chaps.items():
        lines.append("# %s" % CH_TITLES.get(ch, "第%s章" % ch))
        lines.append("")
        for iid, rec in rows:
            lines.extend(md_section(iid, rec, kind))
    path = os.path.join(f1.FIG_DIR if kind == "fig" else f1.TAB_DIR, fname)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
    return path, len(sel), n_done, n_skip, n_fail, miss


def write_status(fig_miss, tab_miss):
    items, dup = load_items()
    figs = [(k, v) for k, v in items.items() if v.get("kind") == "fig"]
    tabs = [(k, v) for k, v in items.items() if v.get("kind") == "tab"]
    total = len(EXPECTED)
    done = sum(1 for _k, v in items.items() if v.get("status", "done") == "done")
    skipped = [(k, v) for k, v in items.items() if v.get("status") in ("skip", "skipped")]
    failed = [(k, v) for k, v in items.items() if v.get("status") in ("fail", "failed")]

    L = []
    L.append("# FIG1 进度包状态（progress_2026-11-07）")
    L.append("")
    L.append("本文件由 code/fig1_index.py 从 code/fig1_*.py 的 source ledger 自动重建；"
             "ledger 是每条图/表的唯一事实来源。")
    L.append("")
    L.append("## 汇总")
    L.append("")
    L.append("- 任务书列出条目：%d 项（不含第 9 章补充项）" % total)
    extra9 = [k for k in items if k.startswith("9_")]
    L.append("- 第 9 章补充项：%d 项（任务书上限 15 项）%s" % (
        len(extra9), "" if not extra9 else "：" + "、".join(extra9)))
    L.append("- 已产出：%d 项（其中图 %d、表 %d）" % (len(items), len(figs), len(tabs)))
    L.append("- 完成：%d；跳过：%d；失败：%d" % (done, len(skipped), len(failed)))
    L.append("- 图缺失：%s" % ("无" if not fig_miss else "、".join(fig_miss)))
    L.append("- 表缺失：%s" % ("无" if not tab_miss else "、".join(tab_miss)))
    rev = [(k, v) for k, v in items.items() if v.get("revision")]
    newn = [(k, v) for k, v in items.items()
            if k not in EXPECTED and not k.startswith("9_")]
    L.append("- 本次修订：%d 项；本次新增：%d 项（不含第 9 章）；详见 docs/FIG1-r_STATUS.md"
             % (len(rev), len(newn)))
    if dup:
        L.append("- 重复条目（多个 ledger 写同一 id）：%s" % "; ".join(
            "%s(%s/%s)" % d for d in dup))
    L.append("")
    L.append("## 逐项")
    L.append("")
    L.append("| 编号 | 类型 | 标题 | 状态 | 脚本 |")
    L.append("|---|---|---|---|---|")
    for k, v in items.items():
        st = {"done": "完成", "skip": "跳过", "skipped": "跳过",
              "fail": "失败", "failed": "失败"}.get(v.get("status", "done"), v.get("status"))
        L.append("| %s | %s | %s | %s | %s |" % (
            k, "图" if v.get("kind") == "fig" else "表",
            (v.get("title_zh") or "").replace("|", "/"), st, v.get("script", "")))
    L.append("")
    if skipped:
        L.append("## 跳过的条目")
        L.append("")
        for k, v in skipped:
            L.append("- %s %s：%s" % (k, v.get("title_zh") or "", v.get("note") or ""))
        L.append("")
    if failed:
        L.append("## 失败的条目")
        L.append("")
        for k, v in failed:
            L.append("- %s %s：%s" % (k, v.get("title_zh") or "", v.get("note") or ""))
        L.append("")
    chk = os.path.join(f1.FIG_DIR, "_check.json")
    L.append("## 逐张检查")
    L.append("")
    if os.path.exists(chk):
        with open(chk, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        recs = data.get("items", data)
        bad = [(k, v) for k, v in recs.items() if not v.get("ok", True)]
        L.append("- 已检查：%d 张" % len(recs))
        L.append("- 通过：%d；有问题：%d" % (len(recs) - len(bad), len(bad)))
        for k, v in bad:
            L.append("  - %s：%s" % (k, "；".join(v.get("problems", []))))
        if data.get("fixed"):
            L.append("- 已修正：")
            for x in data["fixed"]:
                L.append("  - %s" % x)
    else:
        L.append("- 未完成（_check.json 不存在）。")
    L.append("")
    with open(f1.STATUS_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L).rstrip() + "\n")
    return f1.STATUS_PATH


def write_r_status(items):
    """Write docs/FIG1-r_STATUS.md: what this revision changed and what is new."""
    rev = [(k, v) for k, v in items.items() if v.get("revision")]
    newn = [(k, v) for k, v in items.items()
            if k not in EXPECTED and not k.startswith("9_")]
    extra9 = [k for k in items if k.startswith("9_")]
    items_all = list(items.items())

    n_err = 0
    err_path = os.path.join(f1.ROOT, "docs", "errata.md")
    if os.path.exists(err_path):
        with open(err_path, "r", encoding="utf-8") as fh:
            n_err = sum(1 for ln in fh if ln.startswith("## E"))

    L = []
    L.append("# FIG1-r 修订状态（progress_2026-11-07）")
    L.append("")
    L.append("本文件由 code/fig1_index.py 从 source ledger 自动重建；修订条目带 revision 字段，"
             "旧版文件带 previous 字段（R8：旧版改名 <原名>_v1，新版沿用原名）。")
    L.append("")
    L.append("## 汇总")
    L.append("")
    L.append("- 任务书列出的修订：15 项；任务书新增：4 项（6_06、6_07、7_05、9_12）；"
             "本包另加 2 项：2_09（2-150 GeV 全景谱）、3_09（B0 与 B0phi 逐格 f3/f5 差表）")
    L.append("- ledger 中带修订记录的条目：%d 项%s"
             % (len(rev), "" if not rev else "：" + "、".join(k for k, _v in rev)))
    L.append("- 新增条目（不含第 9 章）：%d 项%s"
             % (len(newn), "" if not newn else "：" + "、".join(k for k, _v in newn)))
    L.append("- 第 9 章补充项：%d 项（含 9_12 勘误汇总表）" % len(extra9))
    L.append("- 全包条目：%d 项（图 %d、表 %d）" % (
        len(items_all),
        sum(1 for _k, v in items_all if v.get("kind") == "fig"),
        sum(1 for _k, v in items_all if v.get("kind") == "tab")))
    L.append("- docs/errata.md：%d 条（E01–E%02d）" % (n_err, n_err))
    L.append("")
    L.append("## 修订条目")
    L.append("")
    L.append("| 编号 | 标题 | 修订内容 | 旧版文件 |")
    L.append("|---|---|---|---|")
    for k, v in rev:
        prev = v.get("previous") or "—"
        if isinstance(prev, (list, tuple)):
            prev = "、".join(str(x) for x in prev)
        revn = v.get("revision")
        if isinstance(revn, (list, tuple)):
            revn = "、".join(str(x) for x in revn)
        L.append("| %s | %s | %s | %s |" % (
            k, (v.get("title_zh") or "").replace("|", "/"),
            str(revn or "").replace("|", "/"),
            str(prev).replace("|", "/")))
    L.append("")
    L.append("## 新增条目")
    L.append("")
    L.append("| 编号 | 类型 | 标题 | 说明 |")
    L.append("|---|---|---|---|")
    for k, v in newn:
        L.append("| %s | %s | %s | %s |" % (
            k, "图" if v.get("kind") == "fig" else "表",
            (v.get("title_zh") or "").replace("|", "/"),
            (v.get("note") or "").replace("|", "/")))
    L.append("")
    out = os.path.join(f1.ROOT, "docs", "FIG1-r_STATUS.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L).rstrip() + "\n")
    return out


def main():
    f1.limit_threads(1)
    p1, n1, d1, s1, f1n, m1 = write_index(
        "fig", "FIGURE_INDEX.md", "图索引（progress_2026-11-07）",
        "每张图一节：编号、中文标题、建议 PPT 章节、说明、来源、状态。"
        "图内文字为英文高能物理惯例；尺寸 full=10x5.6 in、half=5x4.2 in；"
        "PNG 300 dpi + PDF 矢量。")
    p2, n2, d2, s2, f2n, m2 = write_index(
        "tab", "TABLE_INDEX.md", "表索引（progress_2026-11-07）",
        "每张表一节：编号、中文标题、建议 PPT 章节、说明、来源、状态。"
        "每表 CSV（机器可读）+ Markdown（可直接粘贴），有效位数与来源一致。")
    p3 = write_status(m1, m2)
    items, _dup = load_items()
    p4 = write_r_status(items)
    print("figs: %d (done %d, skip %d, fail %d) -> %s" % (n1, d1, s1, f1n, p1))
    print("tabs: %d (done %d, skip %d, fail %d) -> %s" % (n2, d2, s2, f2n, p2))
    print("status -> %s" % p3)
    print("fig1-r status -> %s" % p4)


if __name__ == "__main__":
    main()
