import pathlib
p = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_REPORT_2026-11-04.md')
s = p.read_text(encoding='utf-8')
old = '- 2026-11-04 S12：更新 §2 数值 J 闭合、D2/D6 行、§4 第 2/7 条，新增 §7；CURRENT_VALUES 加 numeric Jacobian 行；全文合集重建为 13 部分。\n## 7.'
new = '- 2026-11-04 S12：更新 §2 数值 J 闭合、D2/D6 行、§4 第 2/7 条，新增 §7；CURRENT_VALUES 加 numeric Jacobian 行；全文合集重建为 13 部分。\n\n## 7.'
assert s.count(old) == 1
s = s.replace(old, new)
old2 = '- 全文合集 docs/ROUND3_FULLTEXT_2026-11-04.md（E2；逐字合并，附 sha256）'
new2 = '- 全文合集 docs/ROUND3_FULLTEXT_2026-11-04.md（S12 重建，13 部分；逐字合并，附 sha256）'
assert s.count(old2) == 1
s = s.replace(old2, new2)
p.write_text(s, encoding='utf-8', newline='\n')
print('report fixed', len(s.encode('utf-8')), 'bytes')