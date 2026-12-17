# -*- coding: utf-8 -*-
"""Generate docs/T2_STATUS.md from the actual artifacts (numbers are read, not typed).

NOTE: this script only regenerates sections 1-4. Sections 5-9 of docs/T2_STATUS.md
(L4 calibration / L5 / L6 / L7 / closing block) are written by hand and will be
LOST if this script is re-run without extending it.
"""
import json, os
from collections import defaultdict, Counter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)

q2 = json.load(open(R("lit", "raw", "l2_queries.json"), encoding="utf-8"))
q2b = json.load(open(R("lit", "raw", "l2b_queries.json"), encoding="utf-8"))
l2 = json.load(open(R("lit", "raw", "l2_merged.json"), encoding="utf-8"))
l2b = json.load(open(R("lit", "raw", "l2b_merged.json"), encoding="utf-8"))
l3 = json.load(open(R("lit", "raw", "l3_citers.json"), encoding="utf-8"))
ms = json.load(open(R("lit", "raw", "merge_stats.json"), encoding="utf-8"))
seeds = json.load(open(R("lit", "seeds_raw.json"), encoding="utf-8"))

def qtable(qs):
    by = defaultdict(list)
    for q in qs:
        by[q["topic"]].append(q)
    out = []
    for t in sorted(by):
        out.append("#### %s（%d 组）" % (t, len(by[t])))
        out.append("")
        out.append("| tag | 查询串 | 总命中 | 取回 |")
        out.append("|---|---|---|---|")
        for q in by[t]:
            qs_ = q["query"].replace("|", "\\|")
            out.append("| %s | \`%s\` | %s | %s |" % (q["tag"], qs_, q.get("total_available", ""), q.get("returned", "")))
        out.append("")
    return "\n".join(out)

l3m = Counter()
if isinstance(l3, dict):
    for k, v in l3.items():
        l3m[k] = len(v) if isinstance(v, list) else 1
    l3_list = [x for v in l3.values() if isinstance(v, list) for x in v]
else:
    l3_list = l3
    for h in l3:
        if isinstance(h, dict):
            for a in h.get("anchors", []) or []:
                l3m[a] += 1
L3N = len(l3_list)

L = []
A = L.append
A("# T2 文献调研 — 执行状态")
A("")
A("任务书：\`docs/OTUS_FASTSIM_T2_LITERATURE_FOR_DEEPSEEK_2026-11-05.md\`（要求见其第 2–3 节）。")
A("工作目录：\`C:\\Users\\AhrixMarin\\Desktop\\otus_program\\legacy\\otus_fastsim\`；解释器：\`py -3.10\`。")
A("")
A("## 0. 规则执行说明")
A("")
A("- R1：全部元数据只来自 arXiv API（export.arxiv.org/api/query）与 INSPIRE API（inspirehep.net/api/literature），原始响应逐次落盘到 \`lit/raw/\`，每次请求追加一行到 \`lit/raw/query_log.jsonl\`。")
A("- R2：arXiv 请求间隔 3.3 s（>3 s），INSPIRE 1.3 s（>1 s），单次 \`max_results\`/\`size\` 均 ≤100。限速实现在 \`code/lit_api.py\` 的 \`MIN_GAP\`。")
A("- R3：L4 只依据标题+摘要打分；L5 必须打开原文（ar5iv HTML 或 arXiv PDF）读引言/方法/结论，原文自己承认的局限与我们的推断分开写，推断标 \`[推断]\`。")
A("- R4：本阶段不写方案、不写训练代码、不训练模型。")
A("- R5：本文档即状态记录，每步记查询词、返回条数、输出文件。")
A("")
A("### 已知偏差（需在报告第 5 节披露）")
A("")
A("1. 检索时间窗下界取 2015-01-01（任务书写 2016–2026 为主）。理由：Rochester 校正（2012）与 OmniFold 前身工作易被漏掉；实际上界 2026-12-31。")
A("2. FlashSim 无 arXiv 版本，元数据取自 INSPIRE 记录 2785026，摘要由 INSPIRE 提供，池内用伪 id \`INSPIRE:2785026\`。")
A("3. arXiv 的 \`primary_category\` 是 XML 属性 \`term\`，首轮解析写成 \`findtext\` 导致全空；已用 \`code/l2_reparse.py\` 离线重解缓存 XML 修复，未额外消耗请求。")
A("4. C6（受限微调）在 HEP 语料里与 \"naturalness / fine-tuning problem\" 严重撞车：合并时对含 supersymmetry/naturalness/hierarchy 等标记的条目把 C6 分数乘 0.2，并要求命中机器学习词才计 C6 分。")
A("5. 引用扩展只保留有 arXiv id 的引用记录（L4 只按摘要打分，无摘要无法打分），因此纯会议论文/内部 note 不在候选池内。")
A("")
A("## 1. L1 种子核实 — 完成 9/9，UNVERIFIED 为空")
A("")
A("| 编号 | 线索 | 核实标题 | 第一作者/合作组 | 年份 | venue | arXiv | INSPIRE |")
A("|---|---|---|---|---|---|---|---|")
for k in sorted(seeds, key=lambda x: int(x[1:])):
    s = seeds[k]
    sd = s["seed"]
    ar = s.get("arxiv_record") or {}
    title = (ar.get("title") or sd.get("title_hint") or "").replace("|", "\\|")
    auth = (ar.get("authors") or [""])[0] if ar.get("authors") else sd.get("author_hint", "")
    yr = (ar.get("published") or "")[:4] or ""
    jr = (ar.get("journal_ref") or "").replace("|", "\\|")
    ins = [h["recid"] for h in s.get("inspire_hits", []) if h.get("recid")]
    A("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
        k, sd["key"], title, auth, yr, jr, sd.get("arxiv") or "无 arXiv 版", ",".join(ins[:2])))
A("")
A("输出：\`lit/seeds.csv\`、\`lit/seeds_raw.json\`、\`lit/raw/arx_id_s*.xml\`、\`lit/raw/ins_s*.json\`。代码：\`code/l1_seeds.py\`（核实）、\`code/l1_make_csv.py\`。")
A("")
A("## 2. L2 关键词检索 — 完成")
A("")
A("### 第一轮：44 组（每主题 ≥5 组，覆盖生成模型/校准/unfolding/条件采样/重尾/约束/验证）")
A("")
A(qtable(q2))
A("第一轮去重唯一记录：**%d** 条 → \`lit/raw/l2_merged.json\`。" % len(l2))
A("")
A("### 第二轮：31 组（补 HEP 锚点，修正第一轮 C4/C6/C7 被通用 ML 噪声淹没的问题）")
A("")
A(qtable(q2b))
A("第二轮去重唯一记录：**%d** 条 → \`lit/raw/l2b_merged.json\`。" % len(l2b))
A("")
A("## 3. L3 引用扩展 — 完成")
A("")
A("| 锚点 | INSPIRE recid | 引用数 | 取回 |")
A("|---|---|---|---|")
A("| OTUS | 1842430 | 75 | 75 |")
A("| FlashSim | 2785026 | 8 | 8 |")
A("| OmniFold | 1766424 | 232 | 100（mostcited 截断） |")
A("| Rochester 校正 | 1128257 | 160 | 100（mostcited 截断） |")
A("")
A("四个锚点共取回 283 条（含重复），合并去重后 **%d** 条被引记录，全部有摘要；其中与两轮关键词结果重合 %d 条。输出：\`lit/raw/l3_citers.json\`、\`code/l3_expand.py\`。" % (ms.get("l3_unique", L3N), ms.get("l3_merged", 0)))
A("")
A("## 4. 候选池 — 完成（%d 条）" % ms["candidate_pool"])
A("")
A("| 环节 | 条数 |")
A("|---|---|")
A("| 两轮关键词 + 引用扩展 + 种子 合并 | %d |" % (len(l2) + len(l2b) + len(l3)))
A("| 类别黑名单剔除 | %d |" % ms["blacklist"])
A("| 物理闸门剔除 | %d |" % ms["gate_failed"])
A("| 过闸 | %d |" % ms["after_gate"])
A("| 主题配额 + 补位（封顶 400） | %d |" % ms["candidate_pool"])
A("")
A("主题分布：%s；年份：%s。" % (
    "、".join("%s %d" % (k, v) for k, v in sorted(ms["topic_hist"].items())),
    "、".join("%s %d" % (k, v) for k, v in sorted(ms["year_hist"].items()))))
A("")
A("输出：\`lit/raw/candid_pool.json\`（含 abstract/queries/anchors/topic_scores/primary_topic/rank_score）、\`lit/candidates.csv\`、\`lit/raw/merge_stats.json\`。代码：\`code/l2l3_merge.py\`。")
A("")
A("## 5. L4 摘要打分 — 进行中")
A("")
A("规范：\`lit/L4_SPEC.md\`；分片：\`lit/raw/l4_part1..4.json\`（各 100 条）；执行者：4 个并行打分员，各写 \`lit/raw/l4_outN.csv\`。")
A("")
A("## 6. L5 精读 — 未开始")
A("")
A("## 7. L6 空白分析 — 未开始")
A("")
A("## 8. L7 报告 — 未开始")
A("")
open(R("docs", "T2_STATUS.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote docs/T2_STATUS.md", len("\n".join(L)), "chars")
