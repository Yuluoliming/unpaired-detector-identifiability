import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k,v in d['quantities'].items():
 if 'noz' in k.lower() or 'position' in k.lower() or 'seed_pass' in k:
  print(k,'|',v.get('description'),'|',v.get('source'))
print('--- occasions')
for o in d['occurrences']:
 if 'noz' in o['quantity'].lower() or 'position' in o['quantity'].lower(): print(o['quantity'],o.get('text'))
