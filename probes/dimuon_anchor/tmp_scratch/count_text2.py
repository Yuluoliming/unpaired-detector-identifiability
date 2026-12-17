import yaml, collections, json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=m['quantities']
textq={q for q,v in qs.items() if v.get('category')=='result' and (v.get('source') or {}).get('kind')=='text'}
marked={q for q in textq if '[text-only source]' in (qs[q].get('description') or '')}
occ=[o for o in m['occurrences'] if o.get('quantity') in textq]
occ_marked=[o for o in occ if '[text-only source]' in (qs[o['quantity']].get('description') or '')]
print('TEXTQ',len(textq),'MARKED',len(marked))
print('OCC_TEXT',len(occ),'OCC_MARKED',len(occ_marked))
print('OCC_UNMARKED_SAMPLES')
for o in occ:
    if o['quantity'] not in marked:
        print(o.get('line'),o.get('quantity'),o.get('text'))
