import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',encoding='utf-8'))
print(json.dumps({k:(v if not isinstance(v,dict) else list(v.keys())) for k,v in d.items()},ensure_ascii=False,indent=1))
for arm in ['soft_core','delivered_hist']:
    if arm in d:
        print('ARM',arm,json.dumps(d[arm],ensure_ascii=False,indent=1)[:3000])
c=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_reproducibility.json',encoding='utf-8'))
print('CLOSURE KEYS',list(c.keys()))
print(json.dumps({k:c[k] for k in c if not isinstance(c[k],(list,dict))},ensure_ascii=False,indent=1))
print('nested',json.dumps({k:(list(v.keys()) if isinstance(v,dict) else f'list {len(v)}') for k,v in c.items() if isinstance(v,(list,dict))},ensure_ascii=False,indent=1))
t=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json',encoding='utf-8'))
print('TRUTH KEYS',list(t.keys()))
