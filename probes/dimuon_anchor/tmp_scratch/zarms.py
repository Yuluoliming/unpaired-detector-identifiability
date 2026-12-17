import glob,json
for f in ["v29_withz","v30z_fsr","v30z_fsr_s1","v30z_fsr_s2","v30_noz_ctl","v30_seed3","v30_seed4","v30_seed5","v30_verify"]:
    try:d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+"/hist_validation.json",encoding="utf-8"))
    except Exception as e: print(f,e); continue
    print(f,d["overall_primary"],d.get("checkpoint"))
