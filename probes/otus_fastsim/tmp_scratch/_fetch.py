# -*- coding: utf-8 -*-
import os,sys,time,json,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
import requests
OUT="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/fulltext"; os.makedirs(OUT,exist_ok=True)
ids=["2412.13872","2402.13684","2309.15912","2309.06472","2410.15992","2311.04670","2312.01772","2401.02692","1206.4071","2212.07338","2101.05675"]
res={}
for i in ids:
    p=os.path.join(OUT,i+".pdf")
    if os.path.exists(p) and os.path.getsize(p)>50000:
        res[i]={"ok":True,"size":os.path.getsize(p),"cached":True}; print(i,"cached",res[i]["size"]); continue
    try:
        r=requests.get("https://arxiv.org/pdf/"+i,timeout=90,headers={"User-Agent":"Mozilla/5.0"})
        ok=r.status_code==200 and r.content[:4]==b"%PDF"
        if ok: open(p,"wb").write(r.content)
        res[i]={"ok":ok,"status":r.status_code,"size":len(r.content)}; print(i,res[i])
    except Exception as e:
        res[i]={"ok":False,"err":str(e)[:200]}; print(i,res[i])
    time.sleep(3.3)
json.dump(res,open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b4_fetch.json","w"),indent=1)
