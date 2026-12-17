# -*- coding: utf-8 -*-
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pool = {r["pid"]: r for r in json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "candid_pool.json"), encoding="utf-8"))}
pids = ["P002","P006","P010","P014","P018","P022","P050","P054","P078","P082","P110",
        "P167","P176","P039","P046","P032","P017","P057"]
spec = [{"pid": p, "arxiv": pool[p]["arxiv_id"]} for p in pids if p in pool]
json.dump(spec, open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\l5_spec_pre.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("spec", len(spec), [s["pid"] for s in spec])
