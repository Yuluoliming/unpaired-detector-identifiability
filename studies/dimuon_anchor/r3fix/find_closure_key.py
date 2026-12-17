
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json"))
def walk(o,p=""):
    if isinstance(o,dict):
        for k,v in o.items():
            if "clos" in str(k).lower() or "resid" in str(k).lower():
                print(p+"/"+str(k), "=", json.dumps(v)[:400])
            walk(v,p+"/"+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o[:3]): walk(v,p+f"[{i}]")
walk(d)
