# -*- coding: utf-8 -*-
import glob
for f in glob.glob("docs/**/*.md",recursive=True)+glob.glob("deliverables/**/*.md",recursive=True)+glob.glob("results/**/*.md",recursive=True):
    s=open(f,encoding="utf-8",errors="ignore").read()
    for p in ["19.6%","19.6 %","19.6 percent","+19.6"]:
        if p in s:
            i=s.find(p); print(f,p,s[max(0,i-300):i+200].replace("\n"," "))
