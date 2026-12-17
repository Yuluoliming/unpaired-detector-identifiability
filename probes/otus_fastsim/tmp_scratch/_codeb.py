# -*- coding: utf-8 -*-
import os,requests,fitz
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/venues/codebases_2503.22804.pdf"
if not os.path.exists(p):
    r=requests.get("https://cds.cern.ch/record/2929097/files/2503.22804.pdf",headers={"User-Agent":"Mozilla/5.0"},timeout=120)
    print(r.status_code,len(r.content),r.content[:4])
    if r.content[:4]==b"%PDF": open(p,"wb").write(r.content)
d=fitz.open(p); print("pages",len(d))
for i in range(min(3,len(d))): print("\n=== PAGE",i+1,"===\n",d[i].get_text("text")[:2500])
