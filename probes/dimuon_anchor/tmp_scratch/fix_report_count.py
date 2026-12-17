from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/REPORT_FOLLOWUP_2026-11-04.md')
t=p.read_text(encoding='utf-8')
t=t.replace('823 quantities / 1060 occurrences', '823 quantities / 1060 条登记（论文 1045 个数字 token）')
p.write_text(t,encoding='utf-8')
print('ok')
