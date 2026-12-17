import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for q,meta in d['quantities'].items():
    s=str(meta.get('value',''))+' '+str(meta.get('note',''))+' '+meta.get('name','')
    if any(x in s for x in ['1.4e-5','2.0e-6','1.1e-5','8.5e-5','-0.77','posterior','correlation']):
        print(q, meta)
