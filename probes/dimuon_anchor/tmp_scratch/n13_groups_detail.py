
import json,yaml,collections,os
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
val={}
for r in cr['results']:
    if r.get('computed') is not None: val.setdefault(r['quantity'],r['computed'])
root=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
by=collections.defaultdict(list)
for q,qd in qs.items():
    if qd.get('category') not in ('result','derived'): continue
    if q not in val: continue
    by[round(float(val[q]),12)].append(q)
for v,ids in sorted(by.items(),key=lambda t:(-len(t[1]),t[0])):
    if len(ids)<2: continue
    print('==',v,'n',len(ids))
    for q in sorted(ids):
        qd=qs[q]
        s=qd.get('expr')
        if s is None:
            so=qd.get('source') or {}; s=(so.get('file','')+' :: '+json.dumps(so.get('path'),ensure_ascii=False)) if so.get('file') else json.dumps(so,ensure_ascii=False)
        print('  ',q,'|',qd.get('description','')[:80],'|',s[:150])
