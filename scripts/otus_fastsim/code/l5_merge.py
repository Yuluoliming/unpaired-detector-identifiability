# -*- coding: utf-8 -*-
"""合并 L5 分片标注 → lit/core_annotated.md。只读分片，不改分片。"""
import csv, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\l5_spec.json"), encoding="utf-8"))
papers = spec["papers"] if isinstance(spec, dict) else spec
order = [p["pid"] for p in papers]
by = {r["编号"]: r for r in csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "catalog.csv"), encoding="utf-8-sig"))}

FIELDS = ["问题", "方法", "训练数据", "对象与运动学范围", "验证方式与主要结果", "局限", "与我们的关系"]
blocks, problems = {}, []
for k in range(1, 9):
    p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l5_ann_%d.md" % k)
    if not os.path.exists(p):
        problems.append("missing file ann_%d" % k); continue
    txt = open(p, encoding="utf-8").read()
    parts = re.split(r"^###\s+(P\d{3})\b.*$", txt, flags=re.M)
    # parts[0] 前言行, 之后 pid/text 交替
    for i in range(1, len(parts), 2):
        pid, body = parts[i], parts[i + 1]
        if pid in blocks:
            problems.append("dup pid %s (ann_%d)" % (pid, k)); continue
        missing = [f for f in FIELDS if ("**%s**" % f) not in body]
        if missing:
            problems.append("%s missing fields %s" % (pid, missing))
        blocks[pid] = body.strip()

absent = [p for p in order if p not in blocks]
if absent:
    problems.append("absent pids %s" % absent)
extra = [p for p in blocks if p not in order]
if extra:
    problems.append("unexpected pids %s" % extra)

def topic_key(pid):
    t = by[pid]["所属主题"].split(",")[0].strip() or "C9"
    return (t, 0 if by[pid]["相关度"] == "3" else 1, pid)

out = []
out.append("# L5 核心论文精读（40 篇）")
out.append("")
out.append("本文件是 T2 文献调研的 L5 交付物：对目录中相关度 3 的全部 34 篇与相关度 2 的 6 篇（P020、P039、P046、P047、P084、P172，按方法覆盖度补选）逐篇精读。")
out.append("")
out.append("**读取方式**：每篇正文取自 arXiv 全文（ar5iv HTML，缺失时退 arXiv PDF，经 pdfminer 抽取），缓存于 lit/raw/fulltext/<编号>.txt；元数据（标题/作者/年份/期刊）来自 lit/catalog.csv（其上游为 arXiv API 与 INSPIRE API 原始响应）。除 P018 外均有全文可读；P018（FlashSim）无 arXiv 版，仅依据目录摘要与 INSPIRE 记录 2785026，已在文中注明。")
out.append("")
out.append("**格式**：每篇一节，七个字段——问题 / 方法 / 训练数据 / 对象与运动学范围 / 验证方式与主要结果 / 局限 / 与我们的关系。数字均注明原文位置；凡标注 [推断] 者为标注者判断，非原文陈述。")
out.append("")
out.append("**排序**：按所属主题（C1 探测器快模拟 → C2 校准 → C3 展开 → C4 生成模型 → C5 条件/重尾 → C6 方法 → C7 验证），同主题内相关度 3 在前。")
out.append("")
cur = None
for pid in sorted(order, key=topic_key):
    t = by[pid]["所属主题"].split(",")[0].strip() or "C9"
    if t != cur:
        out.append("## 主题 %s" % t)
        out.append("")
        cur = t
    r = by[pid]
    out.append("### %s %s（%s %s）" % (pid, r["标题"].strip(), r["第一作者"].strip(), r["年份"].strip()))
    out.append("")
    out.append(blocks.get(pid, "（缺）").strip())
    out.append("")
open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "core_annotated.md"), "w", encoding="utf-8").write("\n".join(out))
print("blocks", len(blocks), "order", len(order))
print("problems", len(problems))
for p in problems[:20]:
    print(" -", p)
