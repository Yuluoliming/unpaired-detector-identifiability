import json,glob
for f in glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*/hist_validation.json'):
 try:
  v=json.load(open(f,encoding='utf-8'))['overall_primary']['n_pass']
  if v in (18,21,24): print(f,v)
 except Exception as e: pass
