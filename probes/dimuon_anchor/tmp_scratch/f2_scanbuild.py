import re
from pathlib import Path
root=Path('C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/tmp_release_builds/f2_build')
pats={'email':re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),'win':re.compile(r'[A-Za-z]:[\\/]+Users[\\/]+',re.I),'home':re.compile(r'(?<![\w.])/(?:home|Users)/[A-Za-z0-9._-]+'),'local':re.compile(r'AhrixMarin|otus_rebirth|otus_fastsim',re.I),'cjk':re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]'),'deliv':re.compile(r'deliverables/')}
n=0
for p in sorted(root.rglob('*')):
    if not p.is_file() or p.suffix in ('.npz','.png','.pdf','.pt','.onnx','.gz','.zip','.root'): continue
    try:t=p.read_text(encoding='utf-8')
    except UnicodeDecodeError: continue
    for lab,pat in pats.items():
        for m in pat.finditer(t):
            n+=1
            if n<=20: print(p.relative_to(root),lab,repr(t[max(0,m.start()-50):m.end()+50]))
print('HITS',n)
