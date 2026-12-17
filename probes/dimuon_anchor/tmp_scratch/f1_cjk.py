import yaml,re
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
p=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
for qid,q in list(d['quantities'].items())+[('occ%d'%i,o) for i,o in enumerate(d['occurrences'])]:
    b=yaml.safe_dump(q,allow_unicode=True)
    if p.search(b):
        for m in p.finditer(b):
            print(qid,'|',b[max(0,m.start()-60):m.end()+60].replace('\n',' '))
        break
print('total objs', sum(1 for k,v in list(d['quantities'].items())+[('o',o) for o in d['occurrences']] if p.search(yaml.safe_dump(v,allow_unicode=True))))
