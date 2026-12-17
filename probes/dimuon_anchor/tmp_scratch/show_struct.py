import yaml,json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
n=0
for k,v in m['quantities'].items():
 if v.get('category')=='structural' and v.get('source'):
  print(k,json.dumps(v,indent=1)[:1000]); n+=1
  if n>=4: break
