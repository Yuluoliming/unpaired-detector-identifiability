
import io, os
status = "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND5_FIX_STATUS_2026-11-05.md"
with io.open(status, "r", encoding="utf-8") as f:
    s = f.read()
a7 = """## A7 — 编译

状态：DONE。未改论文。

做了什么：
- 在 paper/ 连续两次运行 pdflatex -interaction=nonstopmode -halt-on-error main.tex，两次退出码均为 0。

结果：
- paper/main.pdf：14 页，1,243,934 bytes；sha256 = 71aa11e334f7068ebbf3360540caa3a2e68169e69a035ebc38a4f92e9c20aaad。
- 日志：0 个未定义引用、0 个未定义 citation、17 个 underfull hbox、1 个 overfull >10pt：128.54657pt，位于 paper/main.tex:1028 的 $w_i$/$\\mu$/$V$/$\\sigma_{\\rm soft}$ 长公式。该公式与 paper/main.tex.bak_round5_a5pre 中逐字节相同，属既有排版问题；A7 不允许其他版式改动，未处理。
- 附录锚点表未溢出；footnotesize 与 tabcolsep 3.5pt 保持。
- 论文未改：76,997 bytes；sha256 = 25959aafaeab0e9fa3c0f61dbf93c3f19e64f55af8f6e1c6dc67630228027f35。

BLOCKED：无。

## A8 — 回复材料与收尾

状态：DONE。

做了什么：
- 在 docs/RESPONSE_NOTES_ROUND3_2026-11-04.md 末尾追加 “Round 5 agreed fixes（2026-11-05）”，逐项映射 M1、M2、M3（部分）、M6、M8（部分）、m1、m3、m8、m14 到论文改动与 JSON 来源；未改正文的项明确写为未改。
- 本文件记录 A7/A8、最终备份、新脚本与最终核对计数。

备份：
- paper/main.tex.bak_round5：72,673 bytes；sha256 = 635ce56c8e64fe454535d78ebce353a433aa968c887f6cb0f590c801a0cba8aa。
- paper/main.tex.bak_round5_a5pre：同上（A5 编辑前）。
- docs/paper_numbers/number_map.yaml.bak_round5：434,613 bytes；sha256 = d798ba1bb055b69840097955e2ef6a65e5da89b422736d0e93359c6c5af5b240。
- docs/paper_numbers/number_map.yaml.bak_round5_a5、docs/paper_numbers/number_map.yaml.bak_claude_r4。

新脚本：
- code/ml/fisher_common_mode.py
- code/ml/best_subsets.py
- code/ml/train_residuals.py
- code/tables/make_tables_round5.py
- tmp/round5_edits.py
- tmp/round5_map_update.py
- tmp/claude_reanchor_20261105.py
- tmp/fix_anchor_nth.py、tmp/fix_anchor_nth2.py、tmp/fix_anchor_nth3.py
- tmp/parse_round5_log.py

结果：
- 论文：76,997 bytes；sha256 = 25959aafaeab0e9fa3c0f61dbf93c3f19e64f55af8f6e1c6dc67630228027f35；结构 section 8 / table 5 / figure 4 / equation 4 / appendix 1 / end 1。
- PDF：14 页，1,243,934 bytes；sha256 = 71aa11e334f7068ebbf3360540caa3a2e68169e69a035ebc38a4f92e9c20aaad。
- number_map.yaml：514,388 bytes；sha256 = 8412e84e34a3e1072534ea7f0e8dab3568c0b2c103820443a88da14e1ad3ccb7；quantity 1000、occurrence 1258。
- 核对脚本：OK 1071, MISMATCH 0, UNSOURCED 0, STRUCTURAL 187, UNMAPPED 0, STALE_ANCHOR 0, SOURCE_ERROR 0（exit 0）。
- 新增数据产物：results/ml/fisher_common_mode.json（含 .v1）、results/ml/best_subsets.json、results/ml/train_residuals_v26.json（含 .v1）、results/tables/anchors_jpsi_v1.csv、results/tables/closure_v26_v1.csv、paper/snippets/anchor_table.tex、paper/snippets/closure_table.tex。

BLOCKED：无。
"""
s = s.replace("## 待办\n\n- A7：两次 pdflatex。\n- A8：收尾块。\n", a7)
with io.open(status, "w", encoding="utf-8", newline="\n") as f:
    f.write(s)

notes = "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RESPONSE_NOTES_ROUND3_2026-11-04.md"
add = """

## Round 5 agreed fixes（2026-11-05）

任务书：docs/ROUND5_AGREED_TASKS_FOR_DEEPSEEK_2026-11-05.md；审稿报告：docs/REVIEW_ROUND5_PRD_2026-11-05.md。下表只记录论文正文的实际改动与来源；未改正文的审稿项明确标为未改，不能读作已落实。

| 审稿项 | 论文改动 | 来源 |
|---|---|---|
| M1 a0 与事件级 common mode 简并 | 摘要加入“widths fix only $a_0^2+2\\sigma_c^2$”与 $a_0=0.14$–$0.91\\%$；Fisher 节在 $b$ 的 12%/10% 句后加入 common-mode 段：$\\theta_0$ 处精确简并、拟合点处 $a_0$ 边际由 0.12% 增至 2.6%、固定总宽度下 $a_0$ 为 0.14–0.91%；Discussion 将 $a_0$ 改称 bounded。 | results/ml/fisher_common_mode.json：fixed_total.a0_lo_pct=0.140613981952、a0_hi_pct=0.913、fisher5.theta0_rho0.null_eigenvalue=23.71945851、fisher6_fitted.a0_marg_pct_rho_free=2.6043612212；论文 current lines 26–29、293–303、888–896、921。 |
| M2 摘要把 a0 写成 momentum scale | 摘要改为“the constant term of the momentum resolution, $a_0$”；Discussion 改为“the constant and $p_T$-dependent resolution terms”。正文不再把 $a_0$ 叫 momentum scale。 | 定义本身；论文 current lines 23–24、888。无新增 JSON。 |
| M3 “the limit is information, not model capacity”（部分） | 删除该句；摘要保留“with this width-and-peak summary the extra capacity is not used”，并加入 12 个训练胞的逐胞残差：网络 0.47%、族 4.1%，对照 anchor 误差 0.35%。未逐字采用审稿人建议的“binding limitations are the summary and the training support”，也未讨论“为何族能学 b 而网络不能”；该项只部分落实。 | results/ml/train_residuals_v26.json：network_meanlim.summary.median_abs_ratio_minus_one_pct=0.47269848999333397、family_5p.summary.median_abs_ratio_minus_one_pct=4.065202915032584；论文 current lines 458–461、35–36。 |
| M6 无独立验证 | Discussion 明确写“No independent validation is available in this ntuple: the precision figures ... are Fisher sensitivities conditional on the four-parameter family, and the closure ... does not validate them.” | 论文 current lines 892–896。无新增 JSON。 |
| M8 可复现性（部分） | 新增附录 Table~\\ref{tab:anchors}：20 行逐胞 $J/\\psi$ anchor（$\\eta$、$p_T$ 区间、$n_{\\rm window}$、$\\sigma_m$、$\\sigma_{\\rm err}$、峰位偏移、可用性）；同时生成 36 行 closure CSV 与 LaTeX 片段。作者/单位、公开归档、closure 表进正文三项未改。 | results/anchoring/summary.json regions.jpsi.slices；results/tables/anchors_jpsi_v1.csv；paper/snippets/anchor_table.tex；paper/snippets/closure_table.tex（未插入正文）。 |
| m1 摘要混用估计量 | 摘要统一用解析 Jacobian：$a_0=0.12$–$0.17\\%$、$b=1.7$–$1.9\\%$，并写明“at two expansion points”；有限差分的 3.9% 留在正文，不进摘要。 | results/ml/analytic_jacobian.json：fisher_subsets[analytic_theta0|19_usable|measured].marginal_pct、fisher_subsets[analytic_fitted|19_usable|measured].marginal_pct；论文 current lines 24–25、283。 |
| m3 “no early stopping”与保留最小 loss checkpoint 矛盾 | 正文改为“keeping the minimum-loss step is a form of early stopping on the training loss”；Methods 改为“the kept checkpoint is the minimum-training-loss step (630 of 700)”。 | results/ml/fit_history_v26_history.json：best_step=630；论文 current lines 210、1074–1075。 |
| m8 Fig. 3 最优子集需列出 cell | 正文写明 best-4 是“an oracle choice over all 3876 subsets”，并列出四个 cell 的区间；best-4 含 40–200 GeV 的 (0,4) 胞，因此与“高 $p_T$ 定 $b$”不矛盾，未加“None of them is a high-$p_T$ cell”句。 | results/ml/best_subsets.json：m.4.n_subsets=3876、m.4.best_cells=[[0,1],[0,4],[2,2],[3,3]]、m.4.best_value_GeV=4.6232987436932904e-4；论文 current lines 351–362。 |
| m14 “best four”/“median four”的 oracle 性质 | 正文写“best four ... oracle choice”与“median four”；图 3 图注改为“the best (oracle) subset at each cell count”。 | results/ml/best_subsets.json；results/ml/selection_recheck.json；论文 current lines 351、355、图 3 图注。 |

未改正文但已完成的审稿相关计算：A4 的 20 行 anchor CSV 与 36 行 closure CSV；A7 的编译；A6 的数字登记。closure 表是否进正文、M8 的公开归档与作者信息，仍需人工决定。
"""
with io.open(notes, "a", encoding="utf-8", newline="\n") as f:
    f.write(add)
print("written", len(s), len(add))
