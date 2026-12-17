import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
n=0
for k,v in d['quantities'].items():
 if v.get('category')=='structural':
  print('QUANT',k,v)
  for o in d['occurrences']:
   if o['quantity']==k: print(' OCC',o); break
  n+=1
  if n>2: break
