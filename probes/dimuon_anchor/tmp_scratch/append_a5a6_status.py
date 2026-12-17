
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND5_FIX_STATUS_2026-11-05.md'
s=open(p,encoding='utf-8').read()
block = r'''
## A5 — 论文修改（A5-1…A5-8）

状态：DONE。唯一改论文的任务。

做了什么：
- 备份 paper/main.tex.bak_round5_a5pre（72,673 B，sha256 635ce56c8e64fe454535d78ebce353a433aa968c887f6cb0f590c801a0cba8aa）。
- 用 tmp/round5_edits.py 一次执行 15 个 tag：A5-1 摘要块、A5-2 common-mode 段、A5-3 no-null 限定、A5-4 Discussion 四处、A5-5 oracle best-4、A5-6 training residuals、A5-7 early stopping、A5-8 附录锚点表、A5-8b Methods 引用。
- A5-1 占位符：A0_LO=0.14、A0_HI=0.91（results/ml/fisher_common_mode.json fixed_total.a0_lo_pct=0.140613981952、a0_hi_pct=0.913），RESID_CLAUSE 为空（网络 0.4727% ≤ 3×0.35%=1.05%）。
- A5-2 使用增长分支（fisher6_fitted.a0_marg_pct_rho_free=2.6043612212 < 100）："with σc and the slope free, the a0 marginal grows from 0.12% to 2.6%"；common-mode 段引用 Sec.~\ref{sec:discussion}。
- A5-6 条件分支冲突：任务写“若网络 ≤1.05% 用 Both”，但族 4.07% 远大于 0.35%，用 Both 会失真；实际写 "Neither model fits its own training cells to the anchor precision: ... 0.47% for the network and 4.1% for the family, against a median anchor error of 0.35%." 已列入 A8 人工决定。
- A5-8 结构：\appendix、\section{Anchor table}、\label{app:anchors}，插入 paper/snippets/anchor_table.tex（去掉注释行），位于 thebibliography 之前；Methods Cell sets 段末加 Table~\ref{tab:anchors}。

结果：
- paper/main.tex：76,997 bytes；sha256 = 25959aafaeab0e9fa3c0f61dbf93c3f19e64f55af8f6e1c6dc67630228027f35；前 16 位 25959aafaeab0e9f。
- 结构：8 \section、5 \begin{table、4 \begin{figure、4 \begin{equation、1 \end{document}、1 \appendix；refs 22、labels 27、cites 19、bibitems 19。
- A5-9 检查通过：所有 \ref 有 \label、所有 \cite 有 \bibitem；旧的 "the momentum scale to"、"limit is information"、"no early stopping" 均为 0。
- 首次核对：exit 1，OK 852、MISMATCH 0、UNSOURCED 0、STRUCTURAL 168、UNMAPPED 238、STALE_ANCHOR 28、SOURCE_ERROR 0（A6 处理）。

BLOCKED：无。

## A6 — 登记新数字

状态：DONE。未改论文。

做了什么：
- 先备份 number_map.yaml 为 .bak_round5_a5；重锚脚本 tmp/claude_reanchor_20261105.py --write 分配 26 个、丢弃 2 个 stale、剩余 212 个 UNMAPPED。
- 新建 tmp/round5_map_update.py：新增 90 个 quantity（7 个结果/公式量、3 个 structural、80 个逐胞锚点量），新增 212 个 occurrence。
- 锚点表 167 个 token：20 行 × 8 列（|η| 下/上、pT 下/上、n_window、σ、σ_err、μ−m_PDG）+ caption 7 个；逐胞量以 v[k] 索引 results/anchoring/summary.json regions.jpsi.slices，σ/σ_err 转 MeV、μ 偏移用 q["jpsi_pdg_mass"]。
- 非表 45 个：摘要 7、Fisher 34、Discussion 2、Methods 2；新量包括 b_marginal_analytic_fitted、a0_marginal_rho_free_fitted、a0_fixed_total_lo/hi_pct、n_subsets_4、res_net/family_train_pct。
- 锚点修正：全行锚点会把 ^2 的上标 2 算进 nth，导致系数 2 未映射；改为含上下文的唯一锚点并显式 nth（例如 "fix only $a_0^2+2" 的 nth=2；a0^2/2 用 "/2$, so the"；best-4 的 0/5/8 用带左/右上下文的唯一片段）。最终 0 UNMAPPED、0 STALE_ANCHOR。

结果：
- docs/paper_numbers/number_map.yaml：514,388 bytes；sha256 = 8412e84e34a3e1072534ea7f0e8dab3568c0b2c103820443a88da14e1ad3ccb7；quantity 1000、occurrence 1258。
- 核对脚本：OK 1071, MISMATCH 0, UNSOURCED 0, STRUCTURAL 187, UNMAPPED 0, STALE_ANCHOR 0, SOURCE_ERROR 0（exit 0）。
- 论文未改，仍为 76,997 B / sha256 25959aaf…。

BLOCKED：无。

'''
marker='## 待办'
if marker not in s: raise SystemExit('marker missing')
s=s.replace(marker, block+marker,1)
s=s.replace('- A5：一次性改论文（A5-1…A5-8），改后核对。\n- A6：登记新数字。\n- A7：两次 pdflatex。\n- A8：收尾块。','- A7：两次 pdflatex。\n- A8：收尾块。')
open(p,'w',encoding='utf-8').write(s)
print('status lines',len(s.splitlines()))
