
from pathlib import Path
t=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md').read_text(encoding='utf-8').splitlines()
for i in range(38,42):
    print(i+1, repr(t[i]))
