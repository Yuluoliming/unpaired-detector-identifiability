import json
u2=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U2_generation.json", encoding="utf-8"))
print("U2 keys:", list(u2.keys()))
print(json.dumps({k:u2[k] for k in u2 if k!="samples"}, indent=1, ensure_ascii=False)[:2500])
s=u2.get("samples")
print("samples type", type(s), (list(s)[:10] if isinstance(s,dict) else None))
if isinstance(s,dict):
    k0=list(s)[0]
    print("sample", k0, json.dumps(s[k0], indent=1, ensure_ascii=False)[:1200])
