# -*- coding: utf-8 -*-
import yaml,re,os
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files=set()
for q in d['quantities'].values():
    s=q.get('source') or {}
    if s.get('file'): files.add(str(s['file']).replace('\\','/'))
pat=re.compile(r'(?i)([A-Za-z]:\\|/home/|/Users/|ahrixmarin|otus_rebirth|otus_fastsim|@[A-Za-z0-9.-]+\.[A-Za-z]{2,})')
hits={}
for f in sorted(files):
    if not os.path.exists(f): continue
    try:
        t=open(f,encoding='utf-8',errors='ignore').read()
    except: continue
    ms=pat.findall(t)
    if ms:
        # unique sample
        lines=[ln.strip()[:160] for ln in t.splitlines() if pat.search(ln)]
        hits[f]=lines[:4]
print('FILES',len(files),'HITS',len(hits))
for f,lines in hits.items():
    print('###',f)
    for l in lines: print('   ',l)
