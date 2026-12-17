import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k,v in d['quantities'].items():
 s=json.dumps(v)
 if 'worst_dir' in s or '0.000920395' in s or 'abs1pct' in s: print(k,json.dumps(v,ensure_ascii=False)[:300])
