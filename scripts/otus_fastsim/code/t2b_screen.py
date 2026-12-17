# -*- coding: utf-8 -*-
import json,re,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
data=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
def t(it): return (it["title"]+" "+it.get("abstract","")).lower()
NEG=("cosmic ray","cosmic-ray","neutrino","icecube","amanda","km3net","antares","dune","medical","cardiac","robot","large language model"," llm","optimizer","muography","air shower","dark matter","quantum circuit")
def neg(x): return any(w in x for w in NEG)
def pick(pred, negate=True):
    out=[]
    for x in data:
        it=x["item"]; s=t(it); ti=it["title"].lower()
        if negate and neg(s): continue
        if pred(s,ti): out.append(x)
    return out
S1=pick(lambda s,ti: ("muon" in s or "dimuon" in s) and any(w in s for w in ("momentum scale","momentum calibration","momentum resolution","scale correction","sagitta","curvature bias","j/psi","upsilon","w-like","z boson mass")) and any(w in s for w in ("lhc","cms","atlas","lhcb","cdf","d0","collider","detector")))
S4=pick(lambda s,ti: any(w in s for w in ("delphes","recast","smearing","parametrization","parametrization","cms open data")) and any(w in s for w in ("muon","dimuon","detector","simulation")))
S5=pick(lambda s,ti: it_year(x)>=2024 if False else False)
def it_year(x):
    try: return int(str(x["item"].get("year") or "0")[:4])
    except: return 0
S5=[x for x in data if it_year(x)>=2024 and any(w in t(x["item"]) for w in ("fast simulation","generative","normalizing flow","diffusion","surrogate","benchmark")) and any(w in t(x["item"]) for w in ("muon","track","tracking")) and not neg(t(x["item"]))]
S3=[]
for x in data:
    s=t(x["item"]); ti=x["item"]["title"].lower()
    if neg(s): continue
    if any(w in ti for w in ("slopp","identifiab","profile likelihood","fisher information","elastic weight","catastrophic forgetting","information geometry","model manifold")):
        S3.append(x)
B3=[]
for x in data:
    if not any(th.startswith("B3:") for th in x["item"].get("themes",[])): continue
    s=t(x["item"])
    if any(w in s for w in ("muon","track","resolution","momentum scale","data-driven","correction","fast simulation","generative","unfolding","calibration")):
        B3.append(x)
for name,arr in [("S1",S1),("S4",S4),("S5",S5),("S3",S3),("B3",B3)]:
    print("\n==",name,len(arr))
    for x in sorted(arr,key=lambda z:str(z["item"].get("year") or "")):
        it=x["item"]
        print(it.get("year"),"|",it["title"][:100])
json.dump({"S1":[x["key"] for x in S1],"S4":[x["key"] for x in S4],"S5":[x["key"] for x in S5],"S3":[x["key"] for x in S3],"B3":[x["key"] for x in B3]},open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/screen_sets.json","w"),ensure_ascii=False,indent=1)
