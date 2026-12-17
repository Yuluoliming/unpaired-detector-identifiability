import json,glob,os
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_withz/hist_validation.json"]:
    if not os.path.exists(p): print("missing",p); continue
    d=json.load(open(p))
    print("==",p, "ckpt",d.get("checkpoint"))
    er=d.get("expectation_ratio")
    if isinstance(er,list):
        print("n",len(er),"pass_abs",sum(abs(x-1)<=0.1 for x in er),"pass_log",sum(abs(__import__('math').log(x))<=__import__('math').log(1.1) for x in er))
    else:
        print(type(er), str(er)[:200])
