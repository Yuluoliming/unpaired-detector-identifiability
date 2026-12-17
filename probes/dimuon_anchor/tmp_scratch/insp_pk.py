import json
for p in [r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_peak_shift_partial.json", r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_kernel_partial.json"]:
 d=json.load(open(p)); print(p, json.dumps(d,indent=1)[:1200])
