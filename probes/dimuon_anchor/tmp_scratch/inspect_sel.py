import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
print('SEL KEYS', list(p.keys()))
for k,v in p.items():
    print(' ',k,type(v).__name__, len(v) if hasattr(v,'__len__') else '')
print(json.dumps({k:(list(v.keys()) if isinstance(v,dict) else v) for k,v in p.items() if not isinstance(v,list)}, indent=1)[:3000])
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json'))
print('PAIR KEYS', list(q.keys()))
for k,v in q.items():
    print(' ',k,type(v).__name__, len(v) if hasattr(v,'__len__') else '')
    if isinstance(v,dict): print('   sub',list(v.keys())[:20])
    if isinstance(v,list) and v: print('   first',json.dumps(v[0])[:300])
