import json
for f in ["observable_gain","angle_residual","projection_angular_bias"]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+".json",encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:4500])
