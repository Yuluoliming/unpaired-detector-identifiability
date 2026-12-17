# -*- coding: utf-8 -*-
import json,glob,os
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json",encoding="utf-8"))
vals={"a":[],"b":[],"c":[]}
for fn in ["injection_chain.json","injection_chain_seed1.json","injection_chain_seed2.json"]:
    dd=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+fn,encoding="utf-8"))
    for r in dd["runs"]:
        lc=r["learned_core"]; vals["a"].append(lc["a_core_median"]); vals["b"].append(lc["b_core_median"]); vals["c"].append(lc["c_core_median"])
print("a",vals["a"]); print("b",vals["b"]); print("c",vals["c"])
def med(x): x=sorted(x); return x[len(x)//2]
for k in vals: print(k,"min",min(vals[k]),"max",max(vals[k]),"median",med(vals[k]))
# pT low
print("pT low", [(1-a/0.00997522659599781)*100 for a in vals["a"]])
print("b/inj", [b/0.00033 for b in vals["b"]])
# run medians anchor widths
w=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json",encoding="utf-8"))
for r in w["runs"]:
    ss=sorted(a["sigma_MeV"] for a in r["anchors"]); print("run",r["sigma_phi_injected"],"median",med(ss),"n",len(ss))
