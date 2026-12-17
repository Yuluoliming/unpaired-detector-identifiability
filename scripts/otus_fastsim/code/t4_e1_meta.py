import json
base = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4"
for name in ("E1_fit_data.json", "E1_fit_mc_z.json"):
    d = json.load(open(base + "\\" + name, encoding="utf-8"))
    print("==", name)
    print(json.dumps(d["meta"], indent=1)[:1800])
    print("caveats:", json.dumps(d.get("caveats"), indent=1)[:900])
    print("reference models:", {k: (v.get("model"), v.get("alt", {}).get("model")) for k, v in d["reference"].items()})
