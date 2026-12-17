import json, pathlib
a=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
b=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_rerun_check/hist_validation.json").read_text(encoding="utf-8"))
def flat(d,p=""):
    o={}
    if isinstance(d,dict):
        for k,v in d.items(): o.update(flat(v,f"{p}/{k}"))
    elif isinstance(d,list):
        for i,v in enumerate(d): o.update(flat(v,f"{p}[{i}]"))
    else: o[p]=d
    return o
A,B=flat(a),flat(b)
keys=sorted(set(A)|set(B))
diff=[(k,A.get(k),B.get(k)) for k in keys if A.get(k)!=B.get(k)]
print(f"leaf values: {len(keys)}   differing: {len(diff)}")
for k,x,y in diff[:12]:
    print(f"  {k}\n     orig {x!r}\n     rerun {y!r}")
if len(diff)>12: print(f"  ... and {len(diff)-12} more")
# how big are the numeric differences?
import math
nums=[(k,x,y) for k,x,y in diff if isinstance(x,(int,float)) and isinstance(y,(int,float))]
if nums:
    rel=[abs(y-x)/max(abs(x),1e-30) for _,x,y in nums]
    print(f"\n  numeric differences: {len(nums)}  median rel {sorted(rel)[len(rel)//2]:.2e}  max {max(rel):.2e}")
