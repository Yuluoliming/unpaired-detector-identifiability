import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
print([k for k in d['quantities'] if k.startswith('z_position_gain')])
for k in [k for k in d['quantities'] if k.startswith('z_position_gain')]: print(k,d['quantities'][k])
