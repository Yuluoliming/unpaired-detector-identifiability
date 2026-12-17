import pathlib
p = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md')
raw = p.read_bytes().decode('utf-8')
crlf = '\r\n' in raw
s = raw.replace('\r\n','\n')
old = '| S13 | TODO |'
assert s.count(old) == 1
s = s.replace(old, '| S13 | DONE |')
block = "### S13 DONE\n- 做了什么. 汇总补充任务 S1–S13 的收尾数据：逐条核对状态表（13/13 DONE，无 BLOCKED、无 PARTIAL）；从 results/ml/numeric_jacobian_fixed.json、fig_fisher_analytic.json、fig_anchor_scaling_analytic.json 与 paper/main.tex 读取最终数值；确认 npz 失效机理已更正、earlier 已清零、pdflatex 两遍通过；列出仍需人工决定的事项。\n- 命令. py -3.10 tmp/s13_check.py（读 JSON 与 paper/main.tex）；py -3.10 tmp/s13_scaling.py（读 k=4 值）；py -3.10 tmp/s13_close.py（本块与表）；py -3.10 tmp/r3fix/merge_s12.py（重建 13 部分合集）；py -3.10 tmp/s12_verify.py（13/13 sha 与 all_present）。\n- 输出文件. docs/ROUND3_FIX_STATUS_2026-11-04.md（本块与表）；docs/ROUND3_FULLTEXT_2026-11-04.md（重建）；tmp/s13_check.py；tmp/s13_scaling.py；tmp/s13_close.py；tmp/s12_verify.json。\n- 关键数字. 数值 J 对解析四参数边际比 1.175/2.370/0.990/0.872（0.198502/3.923450/39.691419/342.124014% 对 0.168945/1.655640/40.086372/392.537233%）；φ 负值 8 seed 均值 0 个，seed5 仅 (2,0) 为 -0.120513，逐 seed 计数 1/0/0/0/1/0/1；论文 cond(J_nC^-1/2)=4.7e3、cond(J_n)=3.2e3；Fisher weakest/strongest=4653.9、σφ 99.1%、a0 93.1%+b 6.8%；选胞 k=4 best/floor 1.1306、median/floor 50.593、中位到 1.4× 需 12 胞；earlier 改写 4/删除 5/保留 0；pdflatex 两遍 exit 0，13 页，main.pdf 1,234,716 B。\n- 与预期核对. 13 条补充任务全部 DONE；S1 的推荐四数与 S2 的解析参考逐位一致；S3 的 4.7e3 与 376 行 4.65e3 同源；S4/S7 的 1.13/50 与 selection_recheck 精确枚举一致；S8 的 9 处 earlier 全部处理（archive 的 9 处未改）；S10 的编译与结构计数通过；S12 的合集 13/13 sha 与 all_present 通过。\n- 修改的文件(含备份). docs/ROUND3_FIX_STATUS_2026-11-04.md（本块与表）；docs/ROUND3_FULLTEXT_2026-11-04.md（重建）。\n- 未做·边界. 主任务 D13 仍 PARTIAL（latexmk 无 perl）；0.4% 方位角方差份额未复核；benchmark 0.0074 与 artifact 0.007264/0.007423 的口径未核清；N2 的 .bak_r3fix2 是恢复副本；S11 的 Python/ 为永久删除。以上均列入需人工决定。".replace('\r\n','\n')
s = s.rstrip('\n') + '\n' + block + '\n'
if crlf: s = s.replace('\n','\r\n')
p.write_bytes(s.encode('utf-8'))
print('status bytes', len(s.encode('utf-8')), 'lines', s.count('\n'))