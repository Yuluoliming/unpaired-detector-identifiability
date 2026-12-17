import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
out={}
for k,v in d['quantities'].items():
 s=str(v.get('description',''))+str(v.get('source',''))
 if 'paired' in k.lower() or 'paired' in s.lower() or 'bootstrap' in k.lower():
  out[k]=v
print(json.dumps(out,indent=1,ensure_ascii=True)[:6000])
