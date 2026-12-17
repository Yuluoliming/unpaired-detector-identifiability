import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
 if o['quantity'] in ('bootstrap_interval_low','bootstrap_interval_high','bootstrap_range_low','bootstrap_range_high') or (o.get('text')=='19' and 'bootstrap' in str(o.get('anchor','')).lower()):
  print(o['quantity'],o.get('text'),repr(o.get('anchor','')[:100]))
print('--- q with 19 desc')
for k,v in d['quantities'].items():
 if 'two-sigma pass count' in v.get('description','') or 'bootstrap' in v.get('description',''): print(k,v.get('description'),v.get('source'))
