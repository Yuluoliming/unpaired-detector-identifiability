import json
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_rerun_partial.json"]:
 d=json.load(open(p)); print(p); print(json.dumps(d['closure'],indent=1)[:600]); print('byreg',json.dumps(d['closure_by_region'],indent=1)[:500]); print('bench',json.dumps(d['benchmark_table'],indent=1)[:500])
