
import json,yaml,re,os,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=mp['quantities']; cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
vals={}
for r in cr['results']:
    if r.get('computed') is not None: vals.setdefault(r['quantity'],r['computed'])
byfile=collections.Counter()
for qid,q in qs.items():
    if q.get('category')!='result': continue
    f=(q.get('source') or {}).get('file','')
    byfile[os.path.basename(f.replace('\\','/'))]+=1
for f,c in byfile.most_common(40): print(c,f)
print('---')
# qids per current values artifact
lines=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines()
for i,l in enumerate(lines,1):
    s=l.strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<3 or cells[0]=='quantity' or set(cells[0])<=set('-: '): continue
    fs=re.findall(r'([\w.-]+\.(?:json|csv|py|npz))',s)
    print(i,cells[0][:60],'| files:',sorted(set(fs))[:6])
