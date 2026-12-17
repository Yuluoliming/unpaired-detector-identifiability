
from pathlib import Path
import re
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
lines=p.read_text(encoding='utf-8').split('\n')
hits=[i for i,l in enumerate(lines) if re.search('earlier',l,re.I)]
print('hits',len(hits),[i+1 for i in hits])
for i in hits:
    print('='*60)
    print('LINE',i+1)
    for j in range(max(0,i-3), min(len(lines),i+4)):
        print(f'{j+1}: {lines[j]}')
