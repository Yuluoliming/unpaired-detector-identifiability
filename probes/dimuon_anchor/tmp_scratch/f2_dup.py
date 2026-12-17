import yaml
from pathlib import Path
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
fs=[]
for q in d['quantities'].values():
    s=q.get('source') or {}
    if s.get('file'): fs.append(s['file'].replace('\\','/'))
print(len(fs),len(set(fs)))
from collections import Counter
print([x for x,n in Counter(fs).items() if n>1])
print(sorted(set(fs))[:3])
