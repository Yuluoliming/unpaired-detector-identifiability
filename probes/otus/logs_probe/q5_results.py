import json
from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/forward_budget/results.json")
print("exists", p.exists())
if p.exists():
    d = json.loads(p.read_text())
    print("keys:", list(d.keys()))
    print(json.dumps(d.get("read"), indent=1)[:1500])
    for sample in ("jpsi","upsilon1s","z"):
        b = d.get("budget",{}).get(sample,{})
        print("\n==",sample, "budget keys:", list(b.keys())[:12])
        # print width by N
        for k,v in b.items():
            if isinstance(v,dict) and "width" in v:
                print("  N",k,"std_z",v["width"].get("pooled_std_z") if isinstance(v.get("width"),dict) else None)
