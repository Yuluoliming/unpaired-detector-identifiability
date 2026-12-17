
import json, hashlib, pathlib
old=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/archive/otus_fastsim/tmp_strays/golden_old.json",encoding="utf-8"))
new=json.load(open("D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/golden_values_Bprime_Aprime.json",encoding="utf-8"))
repo=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values_Bprime_Aprime.json",encoding="utf-8"))
def diff(a,b,pre=""):
    out=[]
    if type(a)!=type(b): return [f"{pre} type {type(a)} vs {type(b)}"]
    if isinstance(a,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a: out.append(f"{pre}/{k} only in new")
            elif k not in b: out.append(f"{pre}/{k} only in old")
            else: out+=diff(a[k],b[k],f"{pre}/{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): out.append(f"{pre} len {len(a)} vs {len(b)}")
        else:
            for i,(x,y) in enumerate(zip(a,b)):
                out+=diff(x,y,f"{pre}[{i}]")
    else:
        if a!=b: out.append(f"{pre}: {a!r} vs {b!r}")
    return out
d_old_new=diff(old,new); d_repo_new=diff(repo,new)
print("old vs new diffs:", len(d_old_new)); print("\n".join(d_old_new[:20]))
print("repo vs new diffs:", len(d_repo_new)); print("\n".join(d_repo_new[:20]))
for p in ("C:/Users/AhrixMarin/Desktop/otus_program/archive/otus_fastsim/tmp_strays/golden_old.json","D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/golden_values_Bprime_Aprime.json","C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values_Bprime_Aprime.json"):
    print(p, hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16], pathlib.Path(p).stat().st_size)
print("new provenance", json.dumps(new.get("generated_by") or new.get("provenance"), ensure_ascii=False)[:400])
s=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
print("S1 provenance", json.dumps(s["provenance"], ensure_ascii=False))
print("S1 seconds", s["seconds"], "golden block", json.dumps(s["golden"], ensure_ascii=False))
