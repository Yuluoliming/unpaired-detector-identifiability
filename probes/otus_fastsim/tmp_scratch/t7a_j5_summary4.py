# -*- coding: utf-8 -*-
import json
q = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json", encoding="utf-8"))
rec = q["records"]["12354_TTbar"]
print("record keys:", list(rec.keys()))
gc = rec.get("golden_check")
print("golden_check:", json.dumps(gc, ensure_ascii=False)[:900])
