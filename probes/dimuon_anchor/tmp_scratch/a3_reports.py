import json
for f in ('fit_report_v26_meanlim.json','fit_report_v26_history.json'):
 d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'+f))
 print(f,d.get('final_loss'),d.get('n_bins'),list(d.keys()))
 print(json.dumps(d.get('per_bin'),indent=1)[:700])
