# -*- coding: utf-8 -*-
import json, os
p=r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4c\K5_crosscheck.json"
with open(p,encoding="utf-8") as f: k5=json.load(f)
for st in ("jpsi","psi2s","ups1s"):
    pk=k5["peaks"][st]
    print("\n###",st,"keys",list(pk.keys()))
    print("sides type",type(pk["sides"]).__name__, "keys", list(pk["sides"].keys()) if isinstance(pk["sides"],dict) else None)
    sides=pk["sides"]
    if isinstance(sides,dict):
        for side,sd in sides.items():
            print(" side",side,"keys",list(sd.keys()))
            print("  sample",json.dumps(sd,ensure_ascii=False)[:2500])
    print("cell_status_reference",json.dumps(pk.get("cell_status_reference"),ensure_ascii=False)[:2000])
