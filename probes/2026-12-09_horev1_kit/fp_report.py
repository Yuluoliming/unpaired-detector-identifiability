import json, math
R=json.load(open("reference_results.json"))["configurations"]; F=json.load(open("fixed_point_raw.json"))
FC=F["configurations"]; out={"stop_test":"delta and s both change < 1e-3 of Hessian errors between rounds, cap 40","configurations":{}}
fin=lambda x:x is not None and not (isinstance(x,float) and math.isnan(x))
big=[]
for cid in R:
    o={"excluded_ref":R[cid]["excluded_cells"],"excluded_fp":FC[cid]["excluded_cells"],"variants":{}}
    for v in R[cid]["variants"]:
        r,f=R[cid]["variants"][v],FC[cid]["variants"][v]; e={}
        for q,k in (("delta","combined_delta1e4"),("s","combined_s")):
            a,b=r[k],f[k]; d=(b["mean"]-a["mean"])/a["err"]
            e[q]={"ref":[a["mean"],a["err"]],"fp":[b["mean"],b["err"]],"diff_in_ref_errors":d}
            if abs(d)>0.3: big.append((cid,v,q,d))
        cl={}
        for c,fc in f["cells"].items():
            rc=r["cells"][c]
            cl[c]={"rounds":fc["rounds"],"converged":fc["converged"],"delta_ref":rc["delta1e4"],"delta_fp":fc["delta1e4"],"s_ref":rc["s"],"s_fp":fc["s"],
                   "shift_in_ref_cell_errors":[(fc["delta1e4"]-rc["delta1e4"])/rc["err_delta1e4"] if fin(rc["err_delta1e4"]) else None,(fc["s"]-rc["s"])/rc["err_s"] if fin(rc["err_s"]) else None],
                   "at_bound_ref":rc["at_bound"],"at_bound_fp":fc["at_bound"],"err_finite_ref":fin(rc["err_delta1e4"]) and fin(rc["err_s"]),"err_finite_fp":fin(fc["err_delta1e4"]) and fin(fc["err_s"])}
            if "not_converged_kind" in fc: cl[c]["not_converged_kind"]=fc["not_converged_kind"]
        e["cells"]=cl; o["variants"][v]=e
    out["configurations"][cid]=o
out["combined_shifts_over_0.3"]=big
json.dump(out,open("fixed_point.json","w"),indent=1)
print("excl differ:",[c for c in R if R[c]["excluded_cells"]!=FC[c]["excluded_cells"]])
print("over 0.3:",big)
mx=max(abs(o["variants"][v][q]["diff_in_ref_errors"]) for o in out["configurations"].values() for v in o["variants"] for q in("delta","s")); print("max combined shift",mx)
nc=[(c,v,k,x["rounds"],x.get("not_converged_kind")) for c,o in out["configurations"].items() for v,e in o["variants"].items() for k,x in e["cells"].items() if not x["converged"]]
print("not converged",len(nc),nc)
import collections; rr=[x["rounds"] for o in out["configurations"].values() for e in o["variants"].values() for x in e["cells"].values()]
print("rounds hist",sorted(collections.Counter(rr).items()))
print("cell shifts >0.3:",[(c,v,k,x["shift_in_ref_cell_errors"]) for c,o in out["configurations"].items() for v,e in o["variants"].items() for k,x in e["cells"].items() if any(t is not None and abs(t)>0.3 for t in x["shift_in_ref_cell_errors"])])
for cid,v in [("A1","N"),("A2","N"),("A4","N"),("A3","N"),("B4","N"),("B5","N"),("B7","N"),("B8","N")]:
    e=out["configurations"][cid]["variants"][v]
    print(cid,v,"delta ref %.3f±%.3f fp %.3f±%.3f (%.3f) | s ref %.4f±%.4f fp %.4f±%.4f (%.3f)"%(*e["delta"]["ref"],*e["delta"]["fp"],e["delta"]["diff_in_ref_errors"],*e["s"]["ref"],*e["s"]["fp"],e["s"]["diff_in_ref_errors"]))
