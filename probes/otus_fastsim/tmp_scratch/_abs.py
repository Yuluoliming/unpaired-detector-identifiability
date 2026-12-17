# -*- coding: utf-8 -*-
import json,re,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
pool=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json",encoding="utf-8"))
keys=["Fast Perfekt","Refining fast simulation","CMS FlashSim","FlashSim prototype","Detector Response Modeling with a Conditional","CURTAINs","Generative Unfolding with Distribution","Multidimensional Deconvolution","Reweighting simulated events","Set-Conditional Set Generation","dE/dx Simulation","SHiP experiment using Generative","Lamarr","Curvature-bias corrections","Momentum scale calibration of the LHCb","Precise muon momentum calibration","Muon Momentum Calibration in ATLAS","Validation of the muon momentum resolution","Muon momentum scale and resolution in pp","Measurement of muon momentum resolution of the ATLAS","Muon Reconstruction Efficiency, Momentum Scale","The Muon Momentum Resolution fo the D0","Deep Generative Models for Detector Signature","CaloChallenge 2022","DELPHES 3","parametrization for fast simulation of muon tracks","Machine learning as an instrument for data unfolding","OmniFold","Machine Learning-based Unfolding for Cross Section","High-Dimensional Unfolding","Unfolding Jet Substructure"]
for k in keys:
    hits=[(kk,it) for kk,it in pool.items() if k.lower() in it["title"].lower()]
    print("\n###",k,len(hits))
    for kk,it in hits[:3]:
        print(kk,"|",it.get("year"),"|",it["title"][:110])
        print("   ",(it.get("abstract") or "")[:330].replace("\n"," "))
