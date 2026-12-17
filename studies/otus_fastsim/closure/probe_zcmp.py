import json,io
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_compare.json",encoding="utf-8"))
print(list(d.keys()))
z=d["regions"]["z"] if "regions" in d and "z" in d["regions"] else d.get("z")
print(type(z), (list(z.keys())[:10] if isinstance(z,dict) else None))
print(json.dumps(z, indent=1)[:2000])
