
import json,yaml,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
res=[q for q,v in qs.items() if v.get('category')=='result']
no=[q for q in res if q not in vals]
print(len(res),len(no))
st=collections.Counter()
for q in no:
    stt=[r['status'] for r in cr['results'] if r['quantity']==q]
    st[(stt[0] if stt else 'NONE')]+=1
print(st)
for q in no[:30]: print(q,qs[q].get('source',{}).get('kind'),qs[q].get('description','')[:80])
