import yaml, collections
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
print('q',len(m['quantities']),'occ',len(m['occurrences']))
print('cat',collections.Counter(v.get('category') for v in m['quantities'].values()))
# occurrence source kinds via quantity source kind
c=collections.Counter()
for o in m['occurrences']:
    q=m['quantities'][o['quantity']].get('source',{})
    if 'expr' in m['quantities'][o['quantity']]: c['expr']+=1
    else: c[q.get('kind','none')]+=1
print('occ kinds',c)
