import re
from pathlib import Path
t=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CELL_SETS_2026-11-05.md').read_text(encoding='utf-8')
start=t.index('## Appendix A')
for line in t[start:].splitlines():
    if line.startswith('| ') and not line.startswith('| Line') and not line.startswith('|---'):
        print(line)
