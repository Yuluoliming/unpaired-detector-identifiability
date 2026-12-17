
import json,yaml,re,os,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=mp['quantities']; cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
rows=[]
for i,l in enumerate(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines(),1):
    s=l.strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<3 or cells[0]=='quantity' or set(cells[0])<=set('-: '): continue
    rows.append((i,s.lower(),cells))
stop=set('the a an of and or in on at to for from with by is are was were as that this these those which what its their our we i it be been being than then only not no all any each per into over under about within without using used use value values paper current artifact row same this'.split())
def toks(t): return [w for w in re.findall(r'[a-z][a-z0-9_]{2,}',t.lower()) if w not in stop]
hits={}
for qid,q in qs.items():
    if q.get('category')!='result' or qid not in vals: continue
    f=os.path.basename(((q.get('source') or {}).get('file','')).replace('\\','/'))
    d=toks(q.get('description',''))
    best=[]
    for i,s,cells in rows:
        fileok = bool(f and f.lower() in s)
        overlap=len(set(d)&set(toks(s)))
        if fileok and overlap>=2: best.append((overlap,i,cells[0]))
    if best:
        best.sort(reverse=True); hits[qid]=best
print('qids mapped',len(hits))
for qid,b in list(hits.items())[:120]:
    print(qid,'->',b[0][1],b[0][2][:55],'|',qs[qid].get('description','')[:100])
