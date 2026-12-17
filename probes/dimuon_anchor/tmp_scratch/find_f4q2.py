import yaml, json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for q,m in d['quantities'].items():
    src=json.dumps(m.get('source',{}))
    desc=m.get('description','')
    if 'parameter_posterior' in src or 'posterior' in desc.lower() or 'correlation' in desc.lower():
        print(q, m)
print('--- occ containing those')
for o in d['occurrences']:
    src=json.dumps(o.get('source',{}))
    if 'parameter_posterior' in src or 'posterior' in str(o.get('note','')).lower():
        print(o)
