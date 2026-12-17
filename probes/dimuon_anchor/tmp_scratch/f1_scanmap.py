import yaml,re,collections
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
pats={'claude':r'(?i)claude','deepseek':r'(?i)deepseek','roundN':r'(?i)round ?[0-9]','Fnum':r'F[0-9]+\)','respnotes':r'(?i)RESPONSE_NOTES|REVIEW_ROUND','deliv':r'deliverables/','cjk':r'[\u3400-\u4dbf\u4e00-\u9fff]'}
for name,p in pats.items():
    hits=[]
    for qid,q in d['quantities'].items():
        blob=yaml.safe_dump(q,allow_unicode=True)
        for m in re.finditer(p,blob): hits.append((qid,blob[max(0,m.start()-40):m.end()+40].replace('\n',' ')))
    for i,o in enumerate(d['occurrences']):
        blob=yaml.safe_dump(o,allow_unicode=True)
        for m in re.finditer(p,blob): hits.append(('occ%d'%i,blob[max(0,m.start()-40):m.end()+40].replace('\n',' ')))
    print(name,len(hits))
    for h in hits[:6]: print('  ',h)
print('meta round4', 'round4_writing' in d['meta'])
