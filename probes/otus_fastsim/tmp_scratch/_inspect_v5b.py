import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_cz_diagnosis.json", encoding="utf-8"))
print(json.dumps(d["attribution"], ensure_ascii=False, indent=1)[:2500])
print("files:", json.dumps(d["files"], ensure_ascii=False)[:800])
