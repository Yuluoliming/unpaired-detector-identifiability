import json, os
arms={
 "v26":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
 "common-3d-frozen":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common/hist_validation.json",
 "common-3d-ft-1e-3":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft/hist_validation.json",
 "common-3d-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft_lr1e4/hist_validation.json",
 "common-1d-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v31_common_a_lr1e4/hist_validation.json",
 "control-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_control_ft_lr1e4/hist_validation.json",
}
for name,path in arms.items():
    d=json.load(open(path))
    total=passed=0
    reg={}
    for r,block in d["regions"].items():
        if r=="z": continue
        rows=block.get("rows",[])
        n=p=0
        for row in rows:
            if "ratio" not in row: continue
            n+=1; total+=1
            if abs(row["ratio"]-1.0)<=0.10: p+=1; passed+=1
        reg[r]=(p,n)
    print(f"{name:20s} {passed}/{total}  {reg}")
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v30_common.pt","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v30_common_ft.pt","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v30_common_ft_lr1e4.pt","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v31_common_a_lr1e4.pt","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v30_control_ft_lr1e4.pt"]:
    print(f, os.path.exists(f), os.path.getsize(f) if os.path.exists(f) else "")
