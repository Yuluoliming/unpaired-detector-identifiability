import yaml
from pathlib import Path
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files=sorted({q['source']['file'] for q in m['quantities'].values() if q.get('source',{}).get('file')})
for rel in files:
    p=Path(rel)
    if p.suffix=='.npz' or not p.exists(): continue
    t=p.read_text(encoding='utf-8',errors='replace')
    hits=[]
    for key in ['AhrixMarin','ahrixmarin','otus_rebirth','MiKTeX','miktex','C:/Users','C:\\Users']:
        if key in t: hits.append(key)
    if hits: print(rel, len(t), hits)
