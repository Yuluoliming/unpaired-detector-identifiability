import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
 if o.get('text')=='120' or 'train in 120' in o.get('anchor',''): print(o['quantity'],o.get('text'),repr(o.get('anchor','')))
for k,v in d['quantities'].items():
 if 'wall' in k.lower() or '120' in str(v.get('description','')) or 'train' in str(v.get('description','')).lower() and 's' in str(v.get('description',''))[-3:]:
  print('Q',k,v.get('description'),v.get('source'))
