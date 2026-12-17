
import json,yaml,collections,os
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
g=collections.defaultdict(list)
for k,v in vals.items():
    if qs[k].get('category') not in ('result','derived'): continue
    g[round(float(v),10)].append(k)
multi={k:v for k,v in g.items() if len(set(v))>1}
for k in sorted(multi,key=lambda x:abs(x)):
    print('###',k)
    for q in multi[k]:
        src=(qs[q].get('source') or {}).get('file','') or qs[q].get('source',{}).get('kind','')
        print(' ',q,'|',src,'|',qs[q].get('description','')[:110])
