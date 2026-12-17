
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_derive_full.json")).read_text(encoding="utf-8"))
print("keys:", list(j.keys()))
print(json.dumps({k: v for k, v in j.items() if not isinstance(v, (list, dict))}, ensure_ascii=False)[:800])
recs = j.get("records") or j.get("per_record")
print("type recs:", type(recs).__name__)
if isinstance(recs, dict):
    k = list(recs)[0]
    print("record key:", k, "->", json.dumps(recs[k], ensure_ascii=False)[:900])
elif isinstance(recs, list):
    print(json.dumps(recs[0], ensure_ascii=False)[:900])
