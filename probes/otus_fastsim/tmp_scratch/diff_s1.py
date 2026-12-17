
import json
old=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/archive/otus_fastsim/tmp_strays/S1_caliber_effect_old.json",encoding="utf-8"))
new=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
def diff(a,b,pre=""):
    out=[]
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b: out.append(f"{pre}/{k} missing")
            else: out+=diff(a[k],b[k],f"{pre}/{k}")
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b): out.append(f"{pre} len")
        else:
            for i,(x,y) in enumerate(zip(a,b)): out+=diff(x,y,f"{pre}[{i}]")
    else:
        if a!=b: out.append(f"{pre}: {a!r} -> {b!r}")
    return out
d=diff(old,new)
print("S1 old vs new diffs:", len(d))
print("\n".join(d[:20]))
print("provenance", json.dumps(new["provenance"], ensure_ascii=False))
