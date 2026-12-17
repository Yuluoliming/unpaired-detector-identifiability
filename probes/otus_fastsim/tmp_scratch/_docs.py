# -*- coding: utf-8 -*-
import os,sys,json,requests,time
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
OUT="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/fulltext"
H={"User-Agent":"Mozilla/5.0"}
for rec,name in [("1429936","K2_CMS-PAS-SMP-14-007"),("2785026","P018_FlashSim")]:
    r=A.lit_api.inspire_query("recid:"+rec,size=1,tag="t2b_doc_"+rec)
    hit=r["hits"]["hits"][0]["metadata"]
    docs=hit.get("documents",[])
    print("\n##",rec,hit.get("titles",[{}])[0].get("title","")[:80],"docs",len(docs))
    for d in docs:
        print("  ",d.get("filename"),d.get("url"),d.get("key"))
        try:
            x=requests.get(d["url"],headers=H,timeout=120)
            print("   ->",x.status_code,x.content[:4],len(x.content))
            if x.status_code==200 and x.content[:4]==b"%PDF":
                open(os.path.join(OUT,name+".pdf"),"wb").write(x.content)
        except Exception as e: print("   ERR",str(e)[:150])
        time.sleep(1.3)
