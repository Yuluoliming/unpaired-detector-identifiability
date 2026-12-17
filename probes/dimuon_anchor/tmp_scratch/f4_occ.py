import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
    if o['quantity']=='train_seconds': print(json.dumps(o,indent=1,ensure_ascii=False))
