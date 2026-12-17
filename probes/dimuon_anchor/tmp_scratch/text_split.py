import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=m['quantities']
md=[]; non=[]
for q,v in qs.items():
    s=v.get('source') or {}
    if v.get('category')=='result' and s.get('kind')=='text':
        (md if str(s.get('file','')).endswith('.md') else non).append((q,s.get('file')))
print('md',len(md),'nonmd',len(non),'total',len(md)+len(non))
for q,f in non: print(q,f)
