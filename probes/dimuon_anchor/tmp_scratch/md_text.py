import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=m['quantities']
for q,v in qs.items():
    s=v.get('source') or {}
    if v.get('category')=='result' and s.get('kind')=='text' and str(s.get('file','')).endswith('.md'):
        print(q,'|',s.get('file'),'|',v.get('description',''))
