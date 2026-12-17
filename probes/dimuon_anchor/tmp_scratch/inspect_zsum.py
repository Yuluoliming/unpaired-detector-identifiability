import json
mp=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json',encoding='utf-8'))
print(json.dumps(mp['summary'],indent=1))
