# -*- coding: utf-8 -*-
import json
p = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_download.json", encoding="utf-8"))
recs = p["records"]
print("records type:", type(recs).__name__, (list(recs.keys()) if isinstance(recs, dict) else len(recs)))
print(json.dumps(recs, ensure_ascii=False)[:2000])
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_derive_full.json", encoding="utf-8"))
print("\nDERIVE records type:", type(d["records"]).__name__)
print(json.dumps(d["records"], ensure_ascii=False)[:2600])
q = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json", encoding="utf-8"))
print("\nPREFIX records type:", type(q["records"]).__name__)
print("summary:", json.dumps(q.get("summary"), ensure_ascii=False)[:3000])
