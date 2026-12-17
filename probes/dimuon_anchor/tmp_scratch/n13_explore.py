
import json,yaml,collections,math,re
root='.'
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
qs=mp['quantities']
print('quantities',len(qs),'occ',len(mp['occurrences']))
print(collections.Counter(v.get('category') for v in qs.values()))
# computed values per qid
vals={}
for r in cr['results']:
    if r.get('computed') is not None and r['quantity'] not in vals:
        vals[r['quantity']]=r['computed']
print('qids with computed',len(vals))
groups=collections.defaultdict(list)
for k,v in vals.items():
    if qs[k].get('category') not in ('result','derived'): continue
    try: key=round(float(v),10)
    except: continue
    groups[key].append(k)
multi={k:g for k,g in groups.items() if len(set(g))>1}
print('multi groups',len(multi),'qids in them',sum(len(g) for g in multi.values()))
for k in sorted(multi, key=lambda x:(abs(x) if isinstance(x,(int,float)) else 0)):
    print(k, len(multi[k]), ','.join(multi[k][:8]))
