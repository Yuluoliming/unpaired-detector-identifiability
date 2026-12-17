
import json,yaml,re,os,collections,math
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
qs=mp['quantities']; vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
lines=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines()
rows=[]
for i,l in enumerate(lines,1):
    s=l.strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<2 or set(cells[0])<=set('-: '): continue
    if cells[0].lower()=='quantity': continue
    rows.append((i,s))
print('rows',len(rows))
def nums(t):
    t=t.replace('{,}','')
    out=[]
    for m in re.finditer(r'(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?(?:\\times10\^\{?[-+]?\d+\}?|e[-+]?\d+)?',t):
        s=m.group(0)
        try:
            if '\\times10^' in s:
                a,b=re.split(r'\\times10\^',s); v=float(a.replace(',',''))*10**int(b.strip('{}'))
            elif 'e' in s.lower() and re.search(r'\de[-+]?\d',s,re.I): v=float(s.replace(',',''))
            else: v=float(s.replace(',',''))
        except: continue
        out.append((s,v))
    return out
# match file base names
def files_of(q):
    src=q.get('source') or {}
    out=[]
    if src.get('file'): out.append(src['file'].replace('\\','/'))
    for m in re.findall(r'[\w./\\-]+\.(?:json|csv|md|py|npz|tex)', json.dumps(q)):
        out.append(m.replace('\\\\','/').replace('\\','/'))
    return out
print('result qids',sum(1 for q in qs.values() if q.get('category')=='result'))
no=[]; match=[]; cand=[]
for qid,q in qs.items():
    if q.get('category')!='result' or qid not in vals: continue
    fs=files_of(q)
    bases=set(os.path.basename(f) for f in fs)
    hits=[(i,s) for i,s in rows if any(b and b in s for b in bases)]
    if not hits:
        no.append(qid); continue
    v=float(vals[qid])
    ok=False
    for i,s in hits:
        for tok,x in nums(s):
            for y in (x,x/100,x*100,x/1000,x*1000):
                if abs(y-v)<=max(1e-9,abs(v)*0.01): ok=True
    if ok: match.append((qid,[i for i,_ in hits]))
    else: cand.append((qid,v,[(i,s[:160]) for i,s in hits]))
print('no row',len(no),'matched',len(match),'candidate mismatch',len(cand))
for qid,v,hits in cand:
    print('---',qid,v,qs[qid].get('description'))
    for i,s in hits[:3]: print('  line',i,s)
