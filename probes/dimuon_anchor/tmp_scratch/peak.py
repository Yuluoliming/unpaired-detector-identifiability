import json,glob
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position.json"]:
    try:
        d=json.load(open(f,encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:3000])
    except Exception as e: print(f,e)
