import yaml,re,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
p=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
n=0
for qid,q in list(d['quantities'].items())+[('occ%d'%i,o) for i,o in enumerate(d['occurrences'])]:
    b=yaml.safe_dump(q,allow_unicode=True)
    ms=list(p.finditer(b))
    if ms:
        n+=1
        if n<=5:
            print(qid,'COUNT',len(ms))
            print(json.dumps(b[max(0,ms[0].start()-100):ms[0].end()+100],ensure_ascii=True))
print('objects with CJK',n)
