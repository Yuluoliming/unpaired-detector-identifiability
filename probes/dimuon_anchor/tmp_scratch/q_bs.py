import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k,v in d['quantities'].items():
 desc=v.get('description','')
 if 'bootstrap' in desc.lower() or 'two-sigma pass count' in desc.lower(): print(k,'|',desc)
