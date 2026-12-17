from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS.md")
s=p.read_text(encoding="utf-8")
s=s.replace("| N2 | Checker skeleton and S-a..S-f self-test | TODO |","| N2 | Checker skeleton and S-a..S-f self-test | DONE |")
block = """
### N2　DONE
- 做了什么：写 code/tools/check_paper_numbers.py。读取 YAML 的 quantities 与 occurrences；支持 json/npz/csv/text/constant/citation/unsourced 六类来源；派生量按依赖递归求值并检测循环；每个 anchor 在空白折叠后的 main.tex 中必须恰好命中一次；按 nth 定位 text 并解析；按 auto/int/sigN/exact/tol_rel 比较；用 N1 位置对照检查覆盖率；输出 JSON 与 Markdown 报告。
- 命令：py -3.10 code/tools/check_paper_numbers.py
- 输出：docs/paper_numbers/number_map.yaml、docs/paper_numbers/check_result.json、docs/paper_numbers/check_report.md
- 种子（S-f 删除前；期望状态与实际一致）：
  | 种子 | 量 | 来源 | 计算值 | 打印值 | 期望 | 实际 |
  |---|---|---|---:|---:|---|---|
  | S-a | sigma(a0) 边际 | analytic 19-cell marginal_pct[0] | 0.168945 | 0.17 | OK | OK |
  | S-b | sigma(phi) 边际 | 同一 table [3] | 392.537233 | 393 | OK | OK |
  | S-c | cond(J_n C^-1/2) | 同一 table cond_JnCinvhalf | 4653.9145 | 4.7e3 | OK | OK |
  | S-d | sigma(phi)/sigma(a0) | 派生 expr | 2323.4593 | 2300 | OK | OK |
  | S-e | network soft mean log^2 r | results/ml/same_estimator_rerun.json benchmark_table.network_soft.out_of_sample.mean_log_sq | 0.00742255 | 0.0074 | OK | OK |
  | S-f | 故意错 10 倍 | 派生 expr（临时） | 0.0742255 | 0.0074 | MISMATCH | MISMATCH |
- S-f 证据：docs/paper_numbers/check_result_seed_f_mismatch.json、docs/paper_numbers/check_report_seed_f_mismatch.md；随后从 YAML 删除 S-f 并重跑。
- 计数（删除 S-f 后）：OK=5 MISMATCH=0 UNSOURCED=0 STRUCTURAL=0 UNMAPPED=1032 STALE_ANCHOR=0 SOURCE_ERROR=0；退出码 0。
- main.tex sha256：65785d082b789838（与 N0 相同：是）
- 备注：UNMAPPED=1032 是预期状态（当前只登记 5 个种子量，覆盖 5 个 N1 出现）；N3 起逐节补全。S-f 删除前运行退出码 1，确认 MISMATCH 会阻止通过。
"""
s=s.rstrip()+"\n"+block
p.write_text(s,encoding="utf-8")
print("chars",len(s))
