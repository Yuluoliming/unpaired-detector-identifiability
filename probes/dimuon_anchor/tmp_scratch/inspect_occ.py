import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
occ=m['occurrences']
print(len(occ))
for o in occ[:3]: print(o)
from collections import Counter
print('qids',len(set(o['quantity'] for o in occ)))
print('top dup anchors')
c=Counter(o.get('anchor','') for o in occ)
for a,n in c.most_common(5): print(n,repr(a[:80]))
