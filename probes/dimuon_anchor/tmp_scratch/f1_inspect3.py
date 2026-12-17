import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
print(list(d.keys()))
for k in d:
    v=d[k]
    print(k, type(v), len(v) if hasattr(v,'__len__') else '')
occ=d.get('occurrences')
print(json.dumps(occ[:3] if isinstance(occ,list) else list(occ.items())[:1],indent=1,ensure_ascii=False)[:1200])
