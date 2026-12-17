import re
from pathlib import Path
t=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CELL_SETS_2026-11-05.md').read_text(encoding='utf-8')
start=t.index('## Appendix A'); end=t.index('## Appendix B')
rows=[l for l in t[start:end].splitlines() if l.startswith('| ') and not l.startswith('| Line') and not l.startswith('|---')]
print('rows',len(rows))
for l in rows:
    m=re.match(r'\|\s*(\d+)\s*\|\s*([^|]+)\|',l)
    if m and m.group(1) in ('266','249','1038','36','37','47','682'):
        print(l)
print('B:')
for l in t[end:].splitlines():
    if l.startswith('| ') and not l.startswith('|---'):
        print(l)
