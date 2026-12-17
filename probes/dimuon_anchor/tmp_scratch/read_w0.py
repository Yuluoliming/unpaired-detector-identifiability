import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w0_background_fraction.json',encoding='utf-8'))
print(json.dumps(r['inclusive_crosscheck'],indent=1))
print(json.dumps(r['comparison'],indent=1))
print('A b',r['estimator_A']['b'],'pred',r['estimator_A']['predicted_ratio'])
