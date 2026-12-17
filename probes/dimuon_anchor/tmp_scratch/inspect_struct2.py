import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
c=0
for o in d['occurrences']:
    if o.get('structural'):
        print(json.dumps(o,ensure_ascii=False)); c+=1
        if c>=2: break
print('keys',sorted(set().union(*[set(o) for o in d['occurrences']])))
