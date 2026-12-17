# -*- coding: utf-8 -*-
import os,sys,json
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
for rec in ["1429936","2785026","2860928"]:
    r=A.lit_api.inspire_query("recid:"+rec,size=1,tag="t2b_meta_"+rec)
    print("\n##",rec,"n",len(r))
    if r: print(json.dumps(r[0],ensure_ascii=False)[:1800])
