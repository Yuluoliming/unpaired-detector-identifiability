import yaml
from collections import defaultdict
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
occ=m['occurrences']
g=defaultdict(list)
for o in occ:
    g[(o.get('anchor'),o.get('text'),o.get('section'))].append(o)
dups=[(k,v) for k,v in g.items() if len(v)>1]
print('groups',len(dups),'extra',sum(len(v)-1 for _,v in dups))
for k,v in dups:
    print('---',repr(k[1]),k[2])
    for o in v: print(o['quantity'],o.get('nth'),o.get('round'),o.get('description',''))
    print(repr(k[0][:160]))
