import json,re
from pathlib import Path
hits=[]
for p in sorted(Path('results').rglob('*.json')):
    try:
        t=p.read_text(encoding='utf-8',errors='replace')
    except Exception: continue
    if '14.4' in t:
        for m in re.finditer(r'.{60}14\.4.{60}',t,re.S):
            hits.append((str(p),m.group(0).replace('\n',' ')))
print('files_with_14.4',len({h[0] for h in hits}))
for h in hits[:15]: print(h)
