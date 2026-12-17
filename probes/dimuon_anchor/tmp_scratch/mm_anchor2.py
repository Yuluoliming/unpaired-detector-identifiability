import yaml, json, collections
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
# build occurrences by key, preserve order
occ=collections.defaultdict(list)
for o in m['occurrences']:
    occ[(o.get('quantity'),o.get('section'),o.get('text'),o.get('nth',1))].append(o)
seen=collections.Counter()
for r in d['results']:
    if r['status']!='MISMATCH': continue
    k=(r['quantity'],r['section'],r['text'],r['nth'])
    i=seen[k]; seen[k]+=1
    o=occ[k][i] if i < len(occ[k]) else None
    print('---',r['quantity'],'line',r['line'],'paper',r['paper'],'computed',r['computed'])
    print('ANCHOR:',(o['anchor'][:120] if o else 'NA'))
