import yaml, collections
from pathlib import Path
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files=sorted({q['source']['file'] for q in m['quantities'].values() if q.get('source',{}).get('file')})
c=collections.Counter(Path(f).suffix for f in files)
print(len(files), c)
for f in files:
    if Path(f).suffix not in ('.json','.csv','.yaml','.yml','.npz','.txt','.md','.tex'):
        print('OTHER',f)
print('npz',[f for f in files if f.endswith('.npz')])
print('missing',[f for f in files if not Path(f).exists()])
