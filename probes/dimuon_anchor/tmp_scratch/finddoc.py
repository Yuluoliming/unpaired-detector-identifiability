# -*- coding: utf-8 -*-
import glob,os,re
pats=["7--11","7-11","7 to 11","one third","19.6","separate toy","1.5--1.7","1.5-1.7"]
for f in glob.glob("docs/**/*.md",recursive=True)+glob.glob("deliverables/**/*.md",recursive=True):
    try: s=open(f,encoding="utf-8",errors="ignore").read()
    except: continue
    for p in pats:
        if p in s:
            i=s.find(p); print(os.path.basename(f),"|",p,"|",s[max(0,i-180):i+120].replace("\n"," ")[:300]); break
