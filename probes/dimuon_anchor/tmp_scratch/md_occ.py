import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=m['quantities']
md={q for q,v in qs.items() if v.get('category')=='result' and (v.get('source') or {}).get('kind')=='text' and str((v.get('source') or {}).get('file','')).endswith('.md')}
occ=[o for o in m['occurrences'] if o.get('quantity') in md]
print('md q',len(md),'occ',len(occ))
for o in occ: print(o.get('quantity'),o.get('section'),o.get('text'))
