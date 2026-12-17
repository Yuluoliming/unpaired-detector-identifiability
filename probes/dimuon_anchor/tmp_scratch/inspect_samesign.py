import json, os
base=r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_verdict.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/continuum_robustness.json"]:
    fp=os.path.join(base,p)
    print("\n==",p, os.path.exists(fp))
    if os.path.exists(fp):
        d=json.load(open(fp,encoding="utf-8"))
        print(json.dumps(d,ensure_ascii=False,indent=1)[:2500])
