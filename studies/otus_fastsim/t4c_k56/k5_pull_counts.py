# -*- coding: utf-8 -*-
import json, os, math
p=r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4c\K5_crosscheck.json"
with open(p,encoding="utf-8") as f: k5=json.load(f)
def fin(x): return isinstance(x,(int,float)) and math.isfinite(x)
for st,pk in k5["peaks"].items():
    print("\n###",st)
    for side,sd in pk["sides"].items():
        pulls=[]; cells=[]
        for c in sd["cells"]:
            has=False
            for m in ("modelA","modelB"):
                for q in ("mu","sigma"):
                    d=c.get("fits",{}).get(m,{}).get("pull",{}).get(q,{})
                    v=d.get("value") if isinstance(d,dict) else None
                    if fin(v):
                        pulls.append((abs(v),v,c["label"],m,q)); has=True
            if has: cells.append(c["label"])
        pulls.sort(reverse=True)
        print(" side",side,"n_pulls",len(pulls),"n_cells",len(cells),"cells",cells)
        print("  n_ge3",sum(1 for x in pulls if x[0]>=3),"top",pulls[:6])
    # g4 ok cells
    for side,sd in pk["sides"].items():
        for c in sd["cells"]:
            if c.get("g4_status")=="ok":
                vals=[]
                for m in ("modelA","modelB"):
                    for q in ("mu","sigma"):
                        d=c.get("fits",{}).get(m,{}).get("pull",{}).get(q,{})
                        v=d.get("value") if isinstance(d,dict) else None
                        vals.append((m,q,v))
                print(" G4OK",side,c["label"],"n_eff_bias",c.get("n_eff_biased"),"vals",vals)
