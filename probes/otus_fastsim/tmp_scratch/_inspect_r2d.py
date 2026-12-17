import json
w3 = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W3_upsilon_full.json", encoding="utf-8"))
print("settings:", json.dumps(w3["settings"], ensure_ascii=False)[:600])
print("summary keys detail:")
for k, v in w3["summary"].items():
    print("  ", k, ":", json.dumps(v, ensure_ascii=False)[:500])
print()
c = w3["cells"]["e0_p2"]
print("cell e0_p2:", json.dumps(c, ensure_ascii=False)[:1500])
print()
print("cells status:", {k: (v.get("usable"), v.get("status")) for k,v in w3["cells"].items()})
