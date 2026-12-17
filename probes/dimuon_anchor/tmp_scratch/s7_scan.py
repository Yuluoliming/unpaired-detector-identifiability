
from pathlib import Path
import re
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
lines=s.split('\n')
col=re.sub(r'\s+',' ',s)
pats=[r'four hundred',r'sixty times',r'1\.23',r'\b400\b',r'6\.8\\times',r'99\.6',r'0\.43\\%',r'1\.96\\,\\theta_0',r'0\.85\\,\\theta_0',r'196']
for pat in pats:
    print('===',pat)
    for m in re.finditer(pat,col):
        a=max(0,m.start()-220); b=min(len(col),m.end()+220)
        print('---',m.start(),'|',col[a:b])
    # line numbers in original
    hits=[]
    for i,l in enumerate(lines,1):
        if re.search(pat,l): hits.append(i)
    print('lines',hits)
