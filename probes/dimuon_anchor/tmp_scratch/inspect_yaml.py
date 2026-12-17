import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
q=d['quantities']; print('nq',len(q)); k=list(q)[:3]; print(k); print(json.dumps({x:q[x] for x in k},indent=1)[:2000])
o=d['occurrences']; print('no',len(o),type(o)); print(json.dumps(o[0] if isinstance(o,list) else list(o.items())[:1],indent=1)[:1000])
