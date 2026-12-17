import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
c=0
for o in d['occurrences']:
 if o.get('category')=='structural':
  print(o); c+=1
  if c>3: break
print('categories',set(str(o.get('category')) for o in d['occurrences']))
print('quantity sample keys',list(d['quantities']['train_seconds'].keys()))
