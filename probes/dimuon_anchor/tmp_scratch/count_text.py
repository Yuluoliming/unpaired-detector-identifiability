import yaml, collections
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=m['quantities']
ks=[q for q,v in qs.items() if v.get('category')=='result' and (v.get('source') or {}).get('kind')=='text']
print('RESULT_TEXT',len(ks))
for q in ks:
    print(q,'|',qs[q].get('description','')[:120])
print('TOTAL_TEXT',sum(1 for v in qs.values() if (v.get('source') or {}).get('kind')=='text'))
