import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k,v in d['quantities'].items():
 s=v.get('source') or {}
 if isinstance(s,dict) and 'q14_covariance' in str(s.get('file','')): print('Q',k,json.dumps(s),v.get('expr'))
print('---flat')
for k in ['flat_best4_over_floor','flat_median4_over_floor']: print(k,json.dumps(d['quantities'][k],ensure_ascii=False))
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json',encoding='utf-8'))
print('q14 keys',list(q))
print(json.dumps(q.get('bootstrap_2sigma_count'),indent=1))
