import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
r = d["resonances"]["jpsi"]
c = r["cells"][0]
print("jpsi cell0 keys:", list(c.keys()))
print(json.dumps(c, indent=1)[:2200])
print("pooled tier keys:", list(r["pooled"]["anchor_acc"].keys()))
print("grid:", json.dumps(d["grid"])[:500])
print("provenance inputs:", [(i["path"].split("\\")[-1], i["rows"], i["used_by"]) for i in d["provenance"]["inputs"]])
print("anchor keys:", list((r.get("anchor") or {}).keys()))
