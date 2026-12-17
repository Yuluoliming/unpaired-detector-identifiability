import yaml,json,collections
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=d['quantities']
print(type(qs), len(qs))
if isinstance(qs,dict):
    k=next(iter(qs)); print('KEY',k); print(json.dumps(qs[k],indent=1,ensure_ascii=False)[:1500])
    items=qs.items()
else:
    print(json.dumps(qs[0],indent=1,ensure_ascii=False)[:1500]); items=[(x.get('id'),x) for x in qs]
c=collections.Counter(o.get('section') for _,q in items for o in q.get('occurrences',[]))
print(c)
n=0
for qid,q in items:
    for o in q.get('occurrences',[]):
        if o.get('section') in ('round4 writing','round5 follow-up'):
            print(json.dumps({'id':qid,**{k:o.get(k) for k in ('section','anchor','text','nth')}},ensure_ascii=False)[:500]); n+=1
            if n>=10: raise SystemExit
