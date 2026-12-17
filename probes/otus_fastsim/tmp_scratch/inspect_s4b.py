
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S4_b5_training.json",encoding="utf-8"))
for k in ("early_stop","identity","identity_checks","timing","deviations","consistency","artifacts","notes"):
    print("==",k,"==")
    print(json.dumps(d.get(k), ensure_ascii=False, indent=1)[:1800])
