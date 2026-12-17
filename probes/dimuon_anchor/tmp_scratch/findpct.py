# -*- coding: utf-8 -*-
import glob
for f in glob.glob("docs/**/*.md",recursive=True)+glob.glob("deliverables/**/*.md",recursive=True):
    s=open(f,encoding="utf-8",errors="ignore").read()
    for p in ["7.6","10.6","7.58","10.65","one third of","1/3"]:
        if p in s:
            i=s.find(p); print(f.split("\\")[-1],p,s[max(0,i-160):i+100].replace("\n"," ")); break
