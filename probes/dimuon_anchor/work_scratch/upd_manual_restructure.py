import pathlib

p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
anchor = "## 11c. 交付物（投稿/精读用）"
add = r"""## 11b. 论文按写作 skill 重排（本轮）

方法来源：`Master-cai/Research-Paper-Writing-Skills`（源自彭思达公开笔记）。采用的硬规则：

1. **一段一个信息，首句即论点**
2. **挑战 -> 洞见 -> 贡献**（摘要与引言）
3. **主张必须有证据**（Abstract/Intro 的每条主张对应一个制品）
4. **反向大纲**校验（逐节首句自报主题）
5. 表格：booktabs、无竖线、caption 在上、标方向、精度一致

| 改动 | 前 | 后 |
| --- | --- | --- |
| 摘要 | **被旧的行编辑拼断**（"projection onto the mass" 直接接 "The projection is cheap..."，并断在 "We quantify the" 后） | 重写，符合 Challenge -> Insight -> Contribution |
| 引言 | 从 OTUS 对比切入，含**已过时的** "no ranking is claimed" | 按逻辑图重写：任务 -> 挑战链 -> 洞见 -> 三条贡献 -> 边界 |
| 正文章节 | `Results` 下 **23 个平铺小节**（研究日志） | `Scope and conventions` -> `Measurement setup` -> `What the resonance anchors constrain` -> `How much information is needed` -> `What limits the measurement` -> `Where the calibration stops` |
| 开发史 | 正文里有 "The pseudo-truth construction, and the defect it contained" | 移入 Methods 作为 "A note on the truth construction" |
| 小节开头 | 6 处是过渡句或重复设置 | 改为直接陈述论点 |
| 术语 | `cell` / `slice` 混用 | 在 Scope 中定义并区分 |
| 表格 | 表头无方向、ASCII `+/-` | 箭头标方向、`\pm`、en dash |

**新增校验脚本**：
- `code/claim_evidence_map.py` —— **19/19** Abstract/Intro 主张均有活的制品
- `work/reverse_outline.py` —— 25 个小节的首句反向大纲
- `PAPER_REVIEW.md` —— 五维自审，含 **needs revision** 项与剩余拒稿风险排序

"""
assert anchor in s
s = s.replace(anchor, add + anchor, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the restructure record")
