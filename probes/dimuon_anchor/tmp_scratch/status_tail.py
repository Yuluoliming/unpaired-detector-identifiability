from pathlib import Path
s=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md').read_text(encoding='utf-8')
i=s.find('## 补充任务')
print('idx',i,'len',len(s))
print(s[i:i+4000])
print('--- tail ---')
print(s[-4000:])
