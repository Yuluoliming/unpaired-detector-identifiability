# -*- coding: utf-8 -*-
import os,sys,json
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
r=A.lit_api.inspire_query("recid:1429936",size=1,tag="t2b_meta_1429936")
print(type(r)); print(json.dumps(r,ensure_ascii=False)[:2500])
