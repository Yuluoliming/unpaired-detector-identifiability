
import json,yaml,re,os,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
rows=[]
for i,l in enumerate(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines(),1):
    s=l.strip()
    if s.startswith('>'): s=s[1:].strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<2 or cells[0].lower()=='quantity' or set(cells[0])<=set('-: '): continue
    rows.append((i,s,cells))
print('rows',len(rows))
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
matched=[];cands=[];norow=[]
for qid,q in qs.items():
    if q.get('category')!='result' or qid not in vals: continue
    src=(q.get('source') or {}); f=src.get('file','').replace('\\','/')
    if not f: norow.append(qid); continue
    base=os.path.basename(f)
    hits=[(i,s,cells) for i,s,cells in rows if base in s]
    if not hits: norow.append(qid); continue
    v=float(vals[qid]); found=False
    for i,s,cells in hits:
        for tok,x in nums(s):
            for y in (x,x/100,x*100,x/1000,x*1000):
                if abs(y-v)<=max(1e-9,abs(v)*0.01): found=True
    if found: matched.append((qid,[i for i,_,_ in hits]))
    else: cands.append((qid,v,f,hits))
print('no row',len(norow),'matched',len(matched),'cands',len(cands))
for qid,v,f,hits in cands:
    print('###',qid,v,f,'|',qs[qid].get('description','')[:100])
    for i,s,cells in hits: print(' row',i,cells[0][:45],'|',cells[1][:150])
