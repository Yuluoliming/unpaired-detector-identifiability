import json
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/closure_fsr_k20/hist_validation.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_rerun_partial.json"]:
    d=json.load(open(p)); print(p, list(d.keys()))
    print(' regions', {k:list(v.keys()) for k,v in d.get('regions',{}).items()})
    print(' bench', list(d.get('benchmark',{}).keys())[:5])
