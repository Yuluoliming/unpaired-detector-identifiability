import json, pathlib, math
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
def same(x,y):
    if isinstance(x,float) and isinstance(y,float) and math.isnan(x) and math.isnan(y): return True
    return x==y
real=[(k,A.get(k),B.get(k)) for k in keys if not same(A.get(k),B.get(k))]
print(f"leaves {len(keys)}   real differences {len(real)}")
for k,x,y in real[:10]: print(f"  {k}: {x!r} vs {y!r}")
# byte-level: is it just NaN spelling?
ra=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_bytes()
rb=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_rerun_check/hist_validation.json").read_bytes()
print(f"\nsizes: {len(ra)} vs {len(rb)} bytes")
if len(ra)==len(rb):
    d=[i for i,(x,y) in enumerate(zip(ra,rb)) if x!=y]
    print(f"  differing bytes: {len(d)}")
    if d:
        i=d[0]; print(f"  first at {i}: {ra[i-40:i+40]!r} vs {rb[i-40:i+40]!r}")
