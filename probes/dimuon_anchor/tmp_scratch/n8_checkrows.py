# -*- coding: utf-8 -*-
import json, numpy as np
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
rows=d["rows"]
def pas(r,k): return abs(r[k]-1)<=0.1
print("soft all",sum(pas(r,"ratio_soft_fit") for r in rows),len(rows))
print("hist all",sum(pas(r,"ratio_fit_fit") for r in rows),len(rows))
ins=[r for r in rows if r["region"]=="jpsi" and r["ipt"]>=1]
out=[r for r in rows if not (r["region"]=="jpsi" and r["ipt"]>=1)]
print("in",len(ins),sum(pas(r,"ratio_soft_fit") for r in ins),sum(pas(r,"ratio_fit_fit") for r in ins))
print("out",len(out),sum(pas(r,"ratio_soft_fit") for r in out),sum(pas(r,"ratio_fit_fit") for r in out))
for reg in ("jpsi","psi2s","ups1s"):
    rr=[r for r in rows if r["region"]==reg]
    print(reg,len(rr),"soft",sum(pas(r,"ratio_soft_fit") for r in rr),"hist",sum(pas(r,"ratio_fit_fit") for r in rr),
          "med_hist_ff",np.median([r["ratio_fit_fit"] for r in rr]),"med_hist_hv?",)
print("in med",np.median([r["ratio_fit_fit"] for r in ins]))
print("out med",np.median([r["ratio_fit_fit"] for r in out]))
f=[r for r in rows if r["region"]=="ups1s" and r["ieta"]==3 and r["ipt"]==2][0]
print("forward",{k:f[k] for k in f})
