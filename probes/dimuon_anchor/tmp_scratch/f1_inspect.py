import yaml,json,collections
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
print(json.dumps(d.get('meta'),indent=1,ensure_ascii=False))
print('quantities',len(d['quantities']))
print(json.dumps(d['quantities'][0],indent=1,ensure_ascii=False)[:1500])
print(collections.Counter(o.get('section') for x in d['quantities'] for o in x.get('occurrences',[])))
n=0
for q in d['quantities']:
    for o in q.get('occurrences',[]):
        if o.get('section') in ('round4 writing','round5 follow-up'):
            print(json.dumps({k:o.get(k) for k in ('section','anchor','text','nth')},ensure_ascii=False)[:400]); n+=1
            if n>=8: raise SystemExit

