import yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
print(list(d))
print(type(d['quantities']), len(d['quantities']))
occ=d.get('occurrences') or d.get('mapping') or d.get('map')
print(type(occ), len(occ) if hasattr(occ,'__len__') else None)
if isinstance(occ,list):
    print(occ[0])
