import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for qid,q in d['quantities'].items():
    s=q.get('source') or {}
    f=str(s.get('file',''))
    if 'paper_numbers' in f: print(qid, f, q.get('category'))
print('gen:')
print(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/GENERATORS.yaml',encoding='utf-8').read())
