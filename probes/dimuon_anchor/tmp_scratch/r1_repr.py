from pathlib import Path
import re
for p in sorted(Path('code').rglob('*.py')):
    try: t=p.read_text(encoding='utf-8',errors='ignore')
    except Exception: continue
    for i,l in enumerate(t.splitlines(),1):
        if re.search(r'otus_rebirth',l,re.I) or re.search(r'AhrixMarin',l,re.I) or re.search(r'Desktop',l,re.I):
            print(repr(p.as_posix()), i, repr(l[:120]))
