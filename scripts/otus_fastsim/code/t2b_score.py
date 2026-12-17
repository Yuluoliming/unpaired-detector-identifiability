# -*- coding: utf-8 -*-
import json,re,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
pool=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json",encoding="utf-8"))
def txt(it): return (it["title"]+" "+it.get("abstract","")).lower()
def has(t,*ws): return any(w in t for w in ws)
out=[]
for k,it in pool.items():
    t=txt(it); title=it["title"].lower()
    hep = has(t,"lhc","cms","atlas","lhcb","collider","particle physics","hep-ex","hep-ph","detector","calorimeter","jet","boson","muon","dimuon")
    muon = has(t,"muon","dimuon") or "μ" in t
    mom = has(t,"momentum","momentum scale","scale correction")
    calib = has(t,"calibrat","scale correction","resolution correction","sagitta","curvature bias","scale and resolution")
    sim = has(t,"simulation","simulated","fast simulation","generative","normalizing flow","diffusion model","emulator","surrogate")
    morph = has(t,"morphing","flows for flows","reweighting","unfolding","omnifold","quantile morphing")
    sloppy = has(t,"slopp","identifiab","profile likelihood","fisher information","elastic weight","catastrophic forgetting","information geometry","continual learning","fine-tuning")
    track = has(t,"track","tracking")
    recast = has(t,"recasting","delphes","cms open data","open data")
    bench = has(t,"benchmark")
    # scoring
    s=0; why=""
    if muon and mom and (calib or "resolution" in t) and hep:
        s=3; why="μ 动量刻度/分辨率校准"
    elif morph and hep and has(t,"detector","simulation","unfolding","morphing"):
        s=3; why="探测器响应/事例形态的修正方法"
    elif sim and (muon or track) and has(t,"generative","normalizing flow","diffusion","machine learning","neural","fast simulation"):
        s=3; why="μ/径迹快模拟"
    elif sloppy and (hep or muon or track):
        s=2; why="可辨识性/sloppy 与 HEP 对象"
    elif morph and hep:
        s=2; why="HEP 中的 morphing/unfolding/重加权"
    elif sim and hep and has(t,"generative","normalizing flow","diffusion","machine learning","neural","emulator"):
        s=2; why="HEP 生成式快模拟（非 μ/径迹）"
    elif recast:
        s=2; why="Delphes/recast/CMS open data 的下游用法"
    elif sloppy:
        s=1; why="可辨识性/持续学习方法（非 HEP）"
    elif hep and (muon or calib):
        s=1; why="HEP 探测器/μ 性能背景"
    elif hep:
        s=1; why="HEP 背景"
    else:
        s=0; why="主题词无交集"
    out.append((s,why,k,it))
from collections import Counter
c=Counter(s for s,_,_,_ in out); print("score dist",c)
for s in (3,2):
    xs=[x for x in out if x[0]==s]
    print("\n== score",s,len(xs))
    for _,why,k,it in xs[:60]:
        print(it.get("year"),"|",it["title"][:105],"|",why,"|",",".join(sorted(set(it["themes"]))))
json.dump([{"score":s,"why":why,"key":k,"item":it} for s,why,k,it in out],open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
