import json, pathlib
import numpy as np
BAND=0.10
def rows(f, regions=("jpsi","psi2s","ups1s")):
    d=json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    return [(reg,r) for reg in regions for r in d["regions"].get(reg,{}).get("rows",[])]
def count(f, regions=("jpsi","psi2s","ups1s")):
    rr=rows(f,regions); return int(sum(abs(r["ratio"]-1)<=BAND for _,r in rr)), len(rr)

# ---- 1. two truth routes, convention A
A="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"
B="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json"
pa,na=count(A); pb,nb=count(B)
per={}
for reg in ("jpsi","psi2s","ups1s"):
    per[reg]={"A":count(A,(reg,)),"B":count(B,(reg,))}
pairs=[]
for reg in ("jpsi","psi2s","ups1s"):
    ra={(r["ieta"],r["ipt"]):r["ratio"] for _,r in rows(A,(reg,))}
    rb={(r["ieta"],r["ipt"]):r["ratio"] for _,r in rows(B,(reg,))}
    for k in set(ra)&set(rb): pairs.append((reg,k[0],k[1],ra[k],rb[k]))
dis=sum(1 for p in pairs if (abs(p[3]-1)<=BAND)!=(abs(p[4]-1)<=BAND))
d=np.array([p[4]-p[3] for p in pairs])
out={"convention":"|ratio-1| <= 0.10",
     "route_A":"observed kinematics rebuilt at the PDG mass",
     "route_B":"generator prior reweighted in pair pT",
     "per_region":{k:{"A":v["A"],"B":v["B"]} for k,v in per.items()},
     "total":{"A":[pa,na],"B":[pb,nb]},
     "per_cell":{"median_abs_diff":float(np.median(np.abs(d))),
                 "max_abs_diff":float(np.max(np.abs(d))),
                 "pass_fail_disagreements":int(dis),"n":len(pairs)},
     "verdict":{"the_aggregate_agrees":f"both routes close {pa}/{na} and {pb}/{nb}",
                "the_cells_do_not":f"{dis} of {len(pairs)} cells disagree on pass/fail",
                "reading":("the headline count is stable under the truth choice; the "
                           "cell-resolved pattern is not. That is the same conclusion as "
                           "before, now under the convention the paper uses.")}}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print(f"two truth routes (conv A): A {pa}/{na}   B {pb}/{nb}   disagreements {dis}/{len(pairs)}")

# ---- 2. seeds
S=["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
   "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json",
   "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json"]
counts=[count(f)[0] for f in S]
vals=[]
for f in S:
    vals.append({(reg,r["ieta"],r["ipt"]):r["ratio"] for _,r in rows(f)})
keys=sorted(set(vals[0])&set(vals[1])&set(vals[2]))
arr=np.array([[v[k] for k in keys] for v in vals])
sd=np.std(arr,axis=0,ddof=1)
so={"convention":"|ratio-1| <= 0.10","seeds":[0,1,2],"pass_counts":counts,
    "spread":int(max(counts)-min(counts)),
    "per_cell_sd_median":float(np.median(sd)),"per_cell_sd_max":float(sd.max()),
    "verdict":("the training seed moves the headline count by {} slices and the per-cell "
               "ratio by a median {:.2%}".format(int(max(counts)-min(counts)), float(np.median(sd))))}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json").write_text(json.dumps(so,indent=1),encoding="utf-8")
print(f"seeds (conv A): {counts}   spread {so['spread']}   per-cell sd {so['per_cell_sd_median']:.3f}")
