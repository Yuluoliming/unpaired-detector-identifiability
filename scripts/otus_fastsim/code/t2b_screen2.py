# -*- coding: utf-8 -*-
import json,re,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
data=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
def t(it): return (it["title"]+" "+it.get("abstract","")).lower()
NEG=("cosmic ray","cosmic-ray","neutrino","icecube","amanda","km3net","antares","dune","medical","cardiac","robot","large language model"," llm","optimizer","muography","air shower","dark matter","quantum circuit","sloppy heap","sloppy identity","gravitational","ligo","lisa","epidemic","battery","geostatistic","building energy")
def neg(s): return any(w in s for w in NEG)
def yr(x):
    try: return int(str(x["item"].get("year") or "0")[:4])
    except: return 0
S1=[x for x in data if ("muon" in t(x["item"])) and any(w in t(x["item"]) for w in ("momentum scale","momentum calibration","momentum resolution","scale correction","sagitta","curvature bias","mass measurement")) and yr(x)>=2008 and not neg(t(x["item"]))]
S2=[x for x in data if yr(x)>=2015 and any(w in t(x["item"]) for w in ("fast simulation","generative","normalizing flow","diffusion model","morphing","unfolding","reweighting")) and any(w in t(x["item"]) for w in ("detector","collider","lhc","cms","atlas","lhcb","calorimeter","jet","particle physics")) and not neg(t(x["item"]))]
S3=[x for x in data if any(w in x["item"]["title"].lower() for w in ("sloppiness","sloppy model","identifiab","profile likelihood","catastrophic forgetting","elastic weight","fisher information","information geometry","model manifold")) and any(w in t(x["item"]) for w in ("parameter","model","network","learning","calibration","inference","hep","detector")) and not neg(t(x["item"]))]
S4=[x for x in data if any(w in t(x["item"]) for w in ("delphes","recast","smearing","parametrization","parametrisation","cms open data")) and any(w in t(x["item"]) for w in ("muon","dimuon","detector","simulation")) and not neg(t(x["item"]))]
S5=[x for x in data if yr(x)>=2024 and any(w in t(x["item"]) for w in ("fast simulation","generative","normalizing flow","diffusion","surrogate","benchmark")) and any(w in t(x["item"]) for w in ("muon","track","tracking")) and any(w in t(x["item"]) for w in ("detector","collider","lhc","cms","atlas","lhcb")) and not neg(t(x["item"]))]
print("counts",len(S1),len(S2),len(S3),len(S4),len(S5))
for name,arr in [("S1",S1),("S2",S2),("S3",S3),("S4",S4),("S5",S5)]:
    print("\n==",name)
    for x in sorted(arr,key=lambda z:(str(z["item"].get("year") or ""),z["item"]["title"])):
        print(x["key"],"|",x["item"].get("year"),"|",x["item"]["title"][:105])
json.dump({n:[x["key"] for x in a] for n,a in [("S1",S1),("S2",S2),("S3",S3),("S4",S4),("S5",S5)]},open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/screen_sets2.json","w"),ensure_ascii=False,indent=1)
