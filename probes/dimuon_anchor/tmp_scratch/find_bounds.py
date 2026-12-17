import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
 if 'less than $8' in o.get('anchor','') or 'within $20' in o.get('anchor','') or 'within $15' in o.get('anchor',''):
  print(o['quantity'],o['text'],repr(o['anchor'][:80]))
