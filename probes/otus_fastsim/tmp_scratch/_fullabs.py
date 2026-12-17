# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
p=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picked.json",encoding="utf-8"))
b=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
want=["High-precision","W-like","Refining fast simulation","CMS FlashSim: End-to-end","FlashSim prototype","CURTAINs","A Data-driven dE/dx","Machine learning as an instrument","Machine Learning-based Unfolding","High-Dimensional Unfolding","Unfolding Jet","A parametrization for fast simulation","Parametrizing the Detector Response","Fast simulation of muons produced","Lamarr","DELPHES 3","Fast simulation of muon detectors","ML-based Fast Simulation of FARICH"]
for x in p:
    if any(w.lower() in x["title"].lower() for w in want):
        print("\n##",x["title"][:90],"|",x.get("journal"),"|",x.get("year"))
        print((x.get("abstract") or "")[:900].replace("\n"," "))
print("\n## K1")
print(b["arxiv"]["2412.13872"]["abstract"][:1200])
print("\n## K2")
print(b["k2"][0]["abstract"][:900])
