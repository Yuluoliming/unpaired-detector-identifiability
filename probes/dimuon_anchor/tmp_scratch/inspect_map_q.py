import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'))
print(type(d), d.keys())
q=d['quantities']
print(type(q), len(q))
for x in q:
 if x.get('name') in ('cm_min_width_pct','cm_bound_pct'):
  print(x)
