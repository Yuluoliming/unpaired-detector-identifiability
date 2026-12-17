# -*- coding: utf-8 -*-
import json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
p=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picked.json",encoding="utf-8"))
want=["Refining fast simulation","CMS FlashSim: End-to-end","FlashSim prototype","A Data-driven dE/dx","CURTAINs","Machine learning as an instrument","Machine Learning-based Unfolding","High-Dimensional Unfolding","Unfolding Jet","Lamarr","Generative machine learning for fast silicon","A Data-Driven Fast Simulation Approach for MAPS","Fast BIB","DELPHES 3","A parametrization for fast simulation","Parametrizing the Detector Response","Fast simulation of muon detectors","ML-based Fast Simulation of FARICH","Fast Muon Simulation in the JUNO"]
for x in p:
    if any(w.lower() in x["title"].lower() for w in want):
        print("\n##",x["title"][:100],"|",x.get("journal"),"|",x.get("year"),"|",x["key"])
        print((x.get("abstract") or "")[:1100].replace("\n"," "))
