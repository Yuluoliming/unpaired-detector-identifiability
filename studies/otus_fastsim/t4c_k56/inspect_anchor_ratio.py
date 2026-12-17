# -*- coding: utf-8 -*-
import json, os
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4c\K6_fsr_impact_per_cell.json"
with open(p, encoding="utf-8") as f:
    k6=json.load(f)
c=k6["resonances"]["jpsi"]["cells"][0]
print("cell keys", sorted(c.keys()))
print("anchor_ratio", json.dumps(c.get("anchor_ratio"), ensure_ascii=False, indent=1)[:3000])
print("all cells anchor_ratio presence:", [(x["label"], type(x.get("anchor_ratio")).__name__) for x in k6["resonances"]["jpsi"]["cells"]])
