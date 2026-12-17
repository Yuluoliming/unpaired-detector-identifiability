import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
anchor = "## 11c. 交付物（投稿/精读用）"
add = """## 11d. 本轮新增（第 2 轮）

| 项 | 内容 | 制品 |
| --- | --- | --- |
| **通过判据口径统一** | 项目里曾**并存两种定义**：`|ratio−1| ≤ 0.10`（validate_hist）与 `|log ratio| ≤ log 1.10`（下游分析），低侧差 1–3 个切片。**已统一为前者并写进论文正文与 Methods** | `pass_convention.json` |
| **2×2 设计完成** | 真值路径 × 事件划分：数据 22/36（全）/ 30/36（留出）；先验 22/36（全）/ 24/36（留出）。留出两臂都更高，但锚点半样本偏移仅 **0.17%**，**跳变在 ±8 模糊度内**，不作泛化更好的声明 | `two_by_two.json`、`half_anchor_offset.json` |
| **事件级共模已界定** | 两参数拟合被否决（**χ²/ndof=4327**，模型忽略 η 依赖）；改用**与模型无关**的界限：最小观测相对宽度 **0.638%** ⇒ **σ_cm < 0.64%**，低于尾部 5.5%、种子 4.1%、锚点 0.43% | `common_mode_bound.json` |
| **种子散布（统一口径后）** | 通过数 **22 / 20 / 20**，跨度 2，逐格中位散布 **4.1%** | `seed_scatter.json` |

""" + anchor
assert anchor in s
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated")
