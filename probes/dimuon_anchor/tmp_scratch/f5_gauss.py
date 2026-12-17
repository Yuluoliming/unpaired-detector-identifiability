import json
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/line_shape_gaussianity.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/residual_gaussianity.json']:
 print('###',p); d=json.load(open(p)); print(json.dumps(d,indent=1)[:5000])
