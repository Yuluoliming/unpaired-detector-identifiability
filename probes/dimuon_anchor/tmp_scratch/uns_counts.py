import yaml, collections
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
c=collections.Counter()
for o in m['occurrences']:
    q=o['quantity']; s=m['quantities'][q]
    if s.get('source',{}).get('kind')=='unsourced' or s.get('category')=='unsourced':
        c[q]+=1
for q,n in c.items(): print(n,q)
print('sum',sum(c.values()))
