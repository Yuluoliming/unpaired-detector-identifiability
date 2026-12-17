import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
anchor = "### 仍然存在的（不是\"没做\"，是边界）"
add = """### 本轮新增的两项结果（第 9 轮）

| 结果 | 内容 | 制品 |
| --- | --- | --- |
| **两条独立真值路径** | 数据重建真值 **22/36** vs 生成器真值（pT 重加权）**20/36**。**计数稳健，逐格不稳健**：18/36 桶的通过/失败相反，中位差 0.055、最大 0.83。两路各有胜负（数据路赢 J/ψ 与 Υ，生成器路赢 ψ(2S)） | `two_truth_routes.json`、`v12_prior_rw/` |
| **信息量 vs 锚点格数的标度律** | 最弱方向不确定度随格数下降，**地板 2.0×10⁻⁴ 由 1% 的锚点精度决定**；**4 格时最好子集已达 3.1×10⁻⁴（距 20 格 1.6 倍），而中位子集 2.8×10⁻²**。⇒ **选哪些格比有多少格重要**；中位子集约 12 格到地板 1.6 倍 | `anchor_scaling.json`、`fig_anchor_scaling.py` |

**这两条把论文的中心从"模型"移到"测量设计"**：响应是 (pT, η) 的函数，共振峰测到它的一个投影；决定投影质量的是**格子在参数空间里的分布**，不是参数量。

""" + anchor
assert anchor in s
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the two new results")
