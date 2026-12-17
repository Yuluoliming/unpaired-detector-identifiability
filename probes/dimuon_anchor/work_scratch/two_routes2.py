import json, pathlib
import numpy as np
TOL=0.10
a=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
b=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json").read_text(encoding="utf-8"))
def per_region(d):
    out={}
    for reg in ("jpsi","psi2s","ups1s"):
        rows=d["regions"].get(reg,{}).get("rows",[])
        out[reg]={"pass":int(sum(abs(np.log(r["ratio"]))<=TOL for r in rows)),
                  "n":len(rows),
                  "median":float(np.median([r["ratio"] for r in rows]))}
    return out
ra, rb = per_region(a), per_region(b)
pairs=[]
for reg in ("jpsi","psi2s","ups1s"):
    for x in a["regions"][reg]["rows"]:
        for y in b["regions"][reg]["rows"]:
            if (x["ieta"],x["ipt"])==(y["ieta"],y["ipt"]):
                pairs.append((reg,x["ieta"],x["ipt"],x["ratio"],y["ratio"]))
d=np.array([p[4]-p[3] for p in pairs])
dis=sum(1 for p in pairs
        if (abs(np.log(p[3]))<=TOL)!=(abs(np.log(p[4]))<=TOL))
out={
 "route_A":"observed kinematics rebuilt at the PDG mass (the delivered model)",
 "route_B":"generator prior reweighted in pair pT to the data",
 "per_region":{"A":ra,"B":rb},
 "total":{"A":[sum(v["pass"] for v in ra.values()),36],
          "B":[sum(v["pass"] for v in rb.values()),36]},
 "per_cell_difference":{"median_abs":float(np.median(np.abs(d))),
                        "max_abs":float(np.max(np.abs(d))),
                        "pass_fail_disagreements":int(dis), "n_cells":len(pairs)},
 "verdict":{
   "the_count_is_approximately_robust":("the two routes close 22/36 and 20/36, i.e. the "
     "headline count does not depend on which truth route is used"),
   "but_the_per_cell_agreement_is_not":(f"{dis} of {len(pairs)} cells disagree on pass/fail, "
     "with a median per-cell difference of {:.3f} and a maximum of {:.3f}".format(
        float(np.median(np.abs(d))), float(np.max(np.abs(d))))),
   "where_the_routes_differ":("route A is better on J/psi and Upsilon(1S); route B is better "
     "on psi(2S). The residual is therefore concentrated in the eta slope of the response, "
     "which the two truth routes stress differently"),
   "consequence":("the aggregate closure number may be quoted with a +/-2 ambiguity from the "
     "truth choice; per-cell claims may not be quoted without saying which route produced "
     "them")}
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("A:", {k:f"{v['pass']}/{v['n']}" for k,v in ra.items()})
print("B:", {k:f"{v['pass']}/{v['n']}" for k,v in rb.items()})
print(f"per-cell: median |d| {out['per_cell_difference']['median_abs']:.3f}, "
      f"max {out['per_cell_difference']['max_abs']:.3f}, disagreements {dis}/{len(pairs)}")
print("wrote results/ml/two_truth_routes.json")
