import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/train_residuals_v26.json'))
for r in d['network_meanlim']['cells']:
 print(r['ieta'],r['ipt'],'n',r['n_sim'],'sim',round(r['sigma_model_MeV'],3),'anchor',round(r['sigma_anchor_MeV'],3),'ratio',round(r['ratio'],4))
