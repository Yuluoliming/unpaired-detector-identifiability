import yaml
from pathlib import Path
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files=sorted({q['source']['file'] for q in m['quantities'].values() if q.get('source',{}).get('file')})
for f in files:
    if Path(f).suffix in ('.md','.py'): print(f)
