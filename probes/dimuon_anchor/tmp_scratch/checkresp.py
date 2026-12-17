from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/response/__init__.py')
t=p.read_text(encoding='utf-8',errors='ignore')
print(repr(t[:100]))
print('otus_rebirth' in t)
import re
print(re.findall(r'otus_rebirth',t,re.I))
