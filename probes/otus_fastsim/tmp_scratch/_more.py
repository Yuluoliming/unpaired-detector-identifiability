# -*- coding: utf-8 -*-
import os,sys,time,requests,json
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
OUT="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/fulltext"; H={"User-Agent":"Mozilla/5.0"}
for aid,name in [("2309.12919","P418_RefiningFastSim")]:
    p=os.path.join(OUT,name+".pdf")
    if not os.path.exists(p):
        r=requests.get("https://arxiv.org/pdf/"+aid,headers=H,timeout=120)
        print(aid,r.status_code,r.content[:4],len(r.content))
        if r.status_code==200 and r.content[:4]==b"%PDF": open(p,"wb").write(r.content)
        time.sleep(3.3)
for q in ['ti:"CMS FlashSim End-to-end simulation"','ti:"Generative machine learning for fast silicon detector simulation"']:
    res=A.lit_api.arxiv_query(q,max_results=5,tag="t2b_t_"+str(abs(hash(q))%10000))
    print("\nQ",q,"n",len(res["entries"]))
    for e in res["entries"][:5]: print(" ",e["arxiv_id"],"|",e["title"][:90],"|",e.get("journal_ref"))
    time.sleep(3.3)
