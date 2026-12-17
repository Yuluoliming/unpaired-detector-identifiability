# -*- coding: utf-8 -*-
import requests,re,os,json
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
H={"User-Agent":"Mozilla/5.0"}
for url in ["https://cds.cern.ch/search?p=reportnumber%3ACMS-PAS-SMP-14-007&of=recjson&ot=recid,title,856",
            "https://doi.org/10.1051/epjconf/202429509020"]:
    try:
        r=requests.get(url,headers=H,timeout=60,allow_redirects=True)
        print("\nURL",url,"->",r.status_code,r.url,"len",len(r.text))
        print(r.text[:1200].replace("\n"," "))
    except Exception as e: print("ERR",url,e)
