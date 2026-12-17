import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
q=d.get('quantities',[])
print('n',len(q))
for x in q:
 if x.get('name') in ('cm_min_width_pct','cm_bound_pct'):
  print(x)
