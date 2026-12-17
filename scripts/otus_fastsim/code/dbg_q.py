# -*- coding: utf-8 -*-
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
q2 = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l2_queries.json"), encoding="utf-8"))
q2b = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l2b_queries.json"), encoding="utf-8"))
print("l2 type", type(q2), len(q2))
print(json.dumps(q2[0] if isinstance(q2, list) else list(q2.items())[0], ensure_ascii=False)[:600])
print("l2b", len(q2b))
print(json.dumps(q2b[0] if isinstance(q2b, list) else list(q2b.items())[0], ensure_ascii=False)[:400])
