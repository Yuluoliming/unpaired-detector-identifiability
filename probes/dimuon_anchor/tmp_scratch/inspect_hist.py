import json
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_history_v26_history.json'))
print({k:v for k,v in h.items() if k!='history'})
hist=h['history']
print('len',len(hist))
for row in hist:
    if row['step'] in (1,100,200,300,400,500,600,630,700) or row['loss']<0.001:
        print(row)
print('min',min(hist,key=lambda r:r['loss']))
