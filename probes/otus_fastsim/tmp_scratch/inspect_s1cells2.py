
import json, statistics
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
cells=d["effect_val"]["cells"]
print(json.dumps(cells[0], ensure_ascii=False, indent=1)[:1200])
print(json.dumps(cells[26], ensure_ascii=False, indent=1)[:900])
