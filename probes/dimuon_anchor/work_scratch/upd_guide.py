import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/plots/style_guide.md")
s = p.read_text(encoding="utf-8")
add = """

---

# 7. 权威参照：OTUS `plot_utils.py` 的实测参数

风格不再靠描述，而是**直接对齐参考实现**：
`C:\\Users\\AhrixMarin\\Desktop\\otus_program\\src\\otus\\utilityFunctions\\plot_utils.py`
（`ratioPlotSingle` 第 318 行、`ratioPlotDouble` 第 458 行、`transportPlot` 第 62 行），
产出 arXiv:2101.08944 的图。本项目移植版：`code/plots/refplots.py`。

| 项 | 参考值 | 本项目 |
| --- | --- | --- |
| 画布 | `pltDim=(4,3)` → `figsize=(6,8)` | 同 |
| 布局 | `GridSpec(4,3, hspace=0.1)`；主图 `gs[0:-1,:]`，比值 `gs[-1,:]` | 同 |
| 直方图 | `histtype='step'`, `linewidth=1.9` | 同 |
| 真值线 | `black` 实线 | 同 |
| 模型线 | `#00BFFF`（deep sky blue）虚线 | 同 |
| 第二模型 | `green` 点线 `(0,(1,1))` | 同 |
| 比值参考线 | `gray` `--`，`zorder=1` | 同 |
| 比试点 | `scatter(s=15, marker='o', color='#00BFFF')` + 独立 `errorbar(ls='none')` | 同 |
| 比值误差 | `ratio·√(1/n₂ + 1/n₁)` | 同 |
| 字号 | y 轴 16、x 轴 **18**、图例 `x-large`、统计文字 14–16 | 同 |
| 网格 | **关闭** | 同 |
| 边框 | 四边 spine 全黑 | 同 |
| 导出 | `dpi=500` | PNG 500 dpi + PDF 矢量 |

**两处有意的偏离，且写在代码注释里**：
1. 字体 `Arial` 在本机不存在，回退 `DejaVu Sans`；
2. 参考实现把统计文字块（W、χ²_R、KS）居中画在主图内，会与高峰碰撞——
   本项目改为**可选**，默认不画，改为在图注中给出中位比值与 χ²/ndf。

## 7.1 为什么参考实现不画网格

OTUS 的对比图靠**比值面板**传达一致性，靠**阶梯轮廓**传达形状；网格线与之一叠加，
读者会先看网格再看数据。**一致性信息全部放在比值面板**，主图保持干净。
本项目原先是开网格的，按参考改正。

## 7.2 已迁移的图

| 图 | 脚本 |
| --- | --- |
| `paper/refstyle_simulator_data_{jpsi,psi2s,ups1s}_mass` | `code/plots/make_paper_figs.py` |
| `paper/mass_independence_corrected` | `code/plots/paper_figures.py` |
| `anchoring/z_anchor_gamma_fix` | `code/anchor_z_fixed.py` |

`paper/ratio_data_simulator_*.png`（早期 9 张）仍保留作为历史记录，**不再用于论文**。
"""
p.write_text(s + add, encoding="utf-8", newline="\n")
print("style guide updated with the reference parameter table")
