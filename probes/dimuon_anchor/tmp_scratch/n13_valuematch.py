
import json,yaml,re,os,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
val={}
for r in cr['results']:
    if r.get('computed') is not None: val.setdefault(r['quantity'],r['computed'])
rows=[]; textbyline={}
for i,l in enumerate(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines(),1):
    s=l.strip()
    if s.startswith('>'): s=s[1:].strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<2 or cells[0].lower()=='quantity' or set(cells[0])<=set('-: '): continue
    rows.append((i,s,cells)); textbyline[i]=s
def nums(t):
    out=[]; t=t.replace('{,}','')
    for m in re.finditer(r'(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?(?:\\times10\^\{?[-+]?\d+\}?|e[-+]?\d+)?',t):
        s=m.group(0)
        try:
            if '\\times10^' in s:
                a,b=re.split(r'\\times10\^',s); v=float(a.replace(',',''))*10**int(b.strip('{}'))
            elif re.search(r'\de[-+]?\d',s,re.I): v=float(s.replace(',',''))
            else: v=float(s.replace(',',''))
        except: continue
        out.append((s,v))
    return out
extra=[]; strict=0; nomatch=0
for qid,q in qs.items():
    if q.get('category')!='result' or qid not in val: continue
    v=float(val[qid]); allrows=[]
    for i,s,cells in rows:
        for tok,x in nums(s):
            for y in (x,x/100,x*100,x/1000,x*1000):
                if abs(y-v)<=max(1e-9,abs(v)*0.01): allrows.append((i,cells[0],tok))
    f=((q.get('source') or {}).get('file','')).replace('\\','/')
    base=os.path.basename(f) if f else ''
    strictrows=[r for r in allrows if base and base in textbyline[r[0]]]
    if strictrows: strict+=1
    elif allrows: extra.append((qid,v,allrows))
    else: nomatch+=1
print('strict',strict,'extra value-match',len(extra),'no numeric match',nomatch)
for qid,v,allrows in extra:
    print(qid,v,'|',qs[qid].get('description','')[:80],'|',[(i,c,t) for i,c,t in allrows[:4]])
