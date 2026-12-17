import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
print(json.dumps(d['quantities']['two_sigma_pass_seed'],ensure_ascii=False,indent=1))
print(json.dumps(d['quantities']['z_position_gain_low'],ensure_ascii=False,indent=1))
print(json.dumps(d['quantities']['z_position_gain_high'],ensure_ascii=False,indent=1))
