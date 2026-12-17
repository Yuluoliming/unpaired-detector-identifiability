import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_chains.json",encoding="utf-8"))
for k,v in d.items():
    print("==",k)
    print(json.dumps({kk:(vv if not isinstance(vv,dict) else "dict(%d)"%len(vv)) for kk,vv in v.items()})[:600])
    for rk,rv in (v.get("regions") or {}).items():
        print("   region",rk, json.dumps(rv)[:200])
