import json
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/closure_fsr_k20/hist_validation.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"]:
 d=json.load(open(p)); print(p); r=d['regions']['jpsi']['rows'][0]; print(r)
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_rerun_partial.json"]:
 d=json.load(open(p)); print('row',d['rows'][0])
