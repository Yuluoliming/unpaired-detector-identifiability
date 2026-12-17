
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
lines=p.read_text(encoding='utf-8').split('\n')
for i,l in enumerate(lines):
    if 'four hundred' in l or ('four' in l and 'hundred' in l):
        print(i+1, repr(l))
        print('\n'.join(f'{j+1}: {lines[j]}' for j in range(max(0,i-3), min(len(lines),i+4))))
