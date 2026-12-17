
from pathlib import Path
BT=chr(96)
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md')
lines=p.read_text(encoding='utf-8').splitlines(keepends=True)
seen=False
out=[]
for l in lines:
    if l.startswith('> | 40-seed closure |') and not seen:
        out.append('> | 40-seed closure | seeds 100-139, same CFG, pass range 16-28/36, median 20, mean 20.475; earlier six-seed spread 18-24 is a different set | '+BT+'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json'+BT+' | superseded 2026-11-04 (see the third-round table above). |\n')
        seen=True
    else:
        out.append(l)
t=''.join(out).replace(chr(92)+BT,BT)
p.write_text(t,encoding='utf-8')
print('restored',seen,'literal_backslashes_left',t.count(chr(92)+BT))
