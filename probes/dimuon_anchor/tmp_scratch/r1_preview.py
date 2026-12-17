from pathlib import Path
import re
root=Path('.')
pats=[('otus_rebirth',re.compile('otus_rebirth',re.I)),('AhrixMarin',re.compile('AhrixMarin',re.I)),('C_backslash',re.compile(r'C:\\\\',re.I)),('C_slash',re.compile(r'C:/',re.I)),('home',re.compile(r'/home/',re.I)),('sessions',re.compile(r'/sessions/',re.I)),('Desktop',re.compile('Desktop',re.I))]
for base in ['code','paper']:
    for p in sorted((root/base).rglob('*')):
        if not p.is_file(): continue
        if p.suffix.lower() not in ('.py','.tex','.md','.txt','.yaml','.yml','.json','.csv','.sh','.bat','.ps1'): continue
        try: lines=p.read_text(encoding='utf-8',errors='ignore').splitlines()
        except Exception: continue
        for i,line in enumerate(lines,1):
            if any(rx.search(line) for _,rx in pats):
                print(f'{p.as_posix()}:{i}:{line.strip()[:300]}')
