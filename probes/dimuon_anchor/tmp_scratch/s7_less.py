
from pathlib import Path
lines=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8').split('\n')
for i,l in enumerate(lines):
    if 'less well determined' in l or 'least well' in l or '2300' in l:
        print(i+1, repr(l))
