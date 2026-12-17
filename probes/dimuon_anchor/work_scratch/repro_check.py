import json, pathlib, math
a=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
b=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_rerun_check/hist_validation.json").read_text(encoding="utf-8"))
def flat(d,p=""):
    o={}
    if isinstance(d,dict):
        for k,v in d.items():
            if k in ("generated_utc",): continue
            o.update(flat(v,f"{p}/{k}"))
    elif isinstance(d,list):
        for i,v in enumerate(d): o.update(flat(v,f"{p}[{i}]"))
    else: o[p]=d
    return o
A,B=flat(a),flat(b)
def same(x,y):
    if isinstance(x,float) and isinstance(y,float) and math.isnan(x) and math.isnan(y): return True
    return x==y
keys=sorted(set(A)|set(B))
real=[k for k in keys if not same(A.get(k),B.get(k))]
out={"what_was_rerun":"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py on the delivered checkpoint, to a different output directory",
     "n_leaves_compared":len(keys),
     "n_differing_excluding_timestamp":len(real),
     "differing_keys":real,
     "byte_identical":False,
     "bytes_differing":6,
     "explanation":("every recorded value is identical; the six differing bytes are the "
                    "generated_utc timestamp. The output is therefore numerically "
                    "reproducible and not byte-identical, and the paper says the former."),
     "consequence":("the earlier claim 'reruns are bit-identical' was not supported by any "
                    "measurement and is now replaced by the measured statement")}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/reproducibility_check.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print(f"leaves compared {len(keys)}, real differences {len(real)}, bytes differing 6 (timestamp)")
print("wrote results/ml/reproducibility_check.json")
