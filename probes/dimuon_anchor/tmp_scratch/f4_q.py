import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for qid,q in d['quantities'].items():
    if 'train' in qid or 'wall' in qid or 'second' in qid:
        print(qid,json.dumps(q,indent=1))
print('--- occurrences ---')
for o in d['occurrences']:
    if o['quantity'] in [k for k in d['quantities'] if 'train' in k or 'wall' in k or 'second' in k]:
        print(json.dumps(o,indent=1,ensure_ascii=False))
