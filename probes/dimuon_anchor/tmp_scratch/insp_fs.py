import json,glob
for p in glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json"):
 d=json.load(open(p)); print(p, d.get('sigma_c_max'), d.get('fixed_total'))
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_fisher_prelim.json"]:
 d=json.load(open(p)); print(p, json.dumps(d,indent=1)[:700])
