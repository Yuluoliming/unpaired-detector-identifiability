
from pathlib import Path
import re
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
col=re.sub(r'\s+',' ',s)
pats=[r'6\.8',r'99\.6',r'0\.43',r'1\.96',r'0\.85',r'196',r'2300',r'three orders',r'forty',r'fifty',r'twelve']
for pat in pats:
    print('===',pat)
    ms=list(re.finditer(pat,col))
    print('count',len(ms))
    for m in ms[:12]:
        a=max(0,m.start()-170); b=min(len(col),m.end()+170)
        print('---',col[a:b])
