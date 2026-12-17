import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k,v in list(d['quantities'].items())[180:]:
 print(k,'|',v.get('category'),'|',v.get('source',{}).get('kind'),'|',v.get('description','')[:70])
