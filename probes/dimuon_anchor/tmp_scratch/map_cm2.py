import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
q=d['quantities']
print(type(q))
for k in ('cm_min_width_pct','cm_bound_pct'):
 print(k, json.dumps(q.get(k),indent=1)[:2000] if isinstance(q,dict) else 'not dict')
