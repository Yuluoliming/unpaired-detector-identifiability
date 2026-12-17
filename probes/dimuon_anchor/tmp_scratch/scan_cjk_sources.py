# -*- coding: utf-8 -*-
import yaml,re,os
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files=set()
for q in d['quantities'].values():
    s=q.get('source') or {}
    if s.get('file'): files.add(str(s['file']).replace('\\','/'))
cjk=re.compile(r'[\u4e00-\u9fff]')
for f in sorted(files):
    if not os.path.exists(f) or f.endswith('.npz'): continue
    try: t=open(f,encoding='utf-8',errors='ignore').read()
    except: continue
    if cjk.search(t):
        lines=[ln.strip()[:120] for ln in t.splitlines() if cjk.search(ln)]
        print('###',f,len(lines))
        for l in lines[:3]: print('   ',l)
