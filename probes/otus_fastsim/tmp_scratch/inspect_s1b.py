
import json
obj = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json", encoding="utf-8"))
print("n_rows_12353:", json.dumps(obj["n_rows_12353"], indent=1))
print("n_rows_crossproc:", json.dumps(obj["n_rows_crossproc"], indent=1)[:2500])
ev = obj["effect_val"]
print("effect_val keys:", list(ev))
print(json.dumps(ev, ensure_ascii=False, indent=1)[:4000])
