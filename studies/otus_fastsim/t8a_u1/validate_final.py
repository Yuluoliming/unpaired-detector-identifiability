import json, os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a","U1_k5_recheck.json"), encoding="utf-8"))
print(json.dumps(d["headline"], indent=1)[:2500])
print("=== variants keys:", list(d["variants"].keys()))
print("=== one entry ===")
print(json.dumps(d["entries"][0], indent=1)[:1500])
