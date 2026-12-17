import hashlib,os,re
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); b=p.read_bytes()
print('paper',len(b),len(b.decode('utf-8')),hashlib.sha256(b).hexdigest(),os.path.getmtime(p))
d=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CELL_SETS_2026-11-05.md').read_text(encoding='utf-8')
print('doc chars',len(d),'lines',d.count(chr(10))+1)
print('D rows',sum(1 for l in d.splitlines() if re.match(r'\| D\d',l)))
for bad in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml','12.595']:
 print('bad?',bad, bad in Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets/cell_sets.tex').read_text(encoding='utf-8'), bad in d)
