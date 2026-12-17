from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS_FOLLOWUP.md')
t=p.read_text(encoding='utf-8')
t=t.replace('论文：paper/main.tex，70,388 B，sha256 d93719f5ef7fab47366362f77ad02158deac0b8c070d94cafc74e8044e7f5b65（M 部分未改）',
            '论文：paper/main.tex，71,570 B，sha256 a758e3d977fbef8bdb4b13f9f061ee4847fbdba5ed1c034ba952a3d9125edd92（最终；M 部分未改，R 部分改 5 处）')
t=t.replace('823 quantities / 1060 occurrences', '823 quantities / 1060 条登记（论文 1045 个数字 token）')
add='''

### E1　DONE
- 做了什么：跑最终核对；写 FOLLOWUP 收尾报告（M 清单、R 逐项处理、建议修改、W 摘要、人工决定）；把 R 部分实际改论文的 5 处逐条追加到第三轮回复材料。
- 命令：py -3.10 code/tools/check_paper_numbers.py
- 输出：docs/paper_numbers/REPORT_FOLLOWUP_2026-11-04.md；docs/RESPONSE_NOTES_ROUND3_2026-11-04.md（第 5 节）
- 关键数字：OK=870 MISMATCH=0 UNSOURCED=1 STRUCTURAL=189 UNMAPPED=0 STALE_ANCHOR=0 SOURCE_ERROR=0，退出码 0；论文 1045 个数字 token / 1060 条登记；paper/main.tex 71,570 B，sha256 a758e3d977fbef8bdb4b13f9f061ee4847fbdba5ed1c034ba952a3d9125edd92；结构计数 section 7、figure 4、table 3、equation 3、end{document} 1。
- 核对计数：OK=870 MISMATCH=0 UNSOURCED=1 STRUCTURAL=189 UNMAPPED=0 STALE_ANCHOR=0 SOURCE_ERROR=0
- main.tex：已改（备份 paper/main.tex.bak_followup；5 处：R1 2 句、R2 2 句/7 个数、R3 1 个数）
- 未做 / 边界：4 项需人工决定——R2 重建 seed/7 个数字（按第 8 节字面 >3）、five-check gate 是否存在、R4 的 0.8% 与 3e-10 精度口径、R3 timestamp 句不精确；详见 REPORT_FOLLOWUP 第 5 节。
'''
if '### E1　DONE' not in t:
    t=t.rstrip()+"\n"+add
p.write_text(t,encoding='utf-8')
print('ok',len(t))
