import json
j=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/train_residuals_v26.json'))
print('network meanlim rows')
for c in j['network_meanlim']['cells']:
    print((c['ieta'],c['ipt']),'ratio',round(c['ratio'],5),'model',round(c['sigma_model_MeV'],3),'anchor',round(c['sigma_anchor_MeV'],3),'pull',round(c['pull'],2),'mu_model',round(c['mu_model_GeV'],5),'mu_anchor',round(c['mu_anchor_GeV'],5))
print('family truth rows')
for c in j['family_5p']['cells']:
    print((c['ieta'],c['ipt']),'ratio',round(c['ratio'],5),'model',round(c['sigma_model_MeV'],3),'anchor',round(c['sigma_anchor_MeV'],3),'pull',round(c['pull'],2))
print('family reco rows')
for c in j['family_5p_reco_bins']['cells']:
    print((c['ieta'],c['ipt']),'ratio',round(c['ratio'],5),'model',round(c['sigma_model_MeV'],3),'anchor',round(c['sigma_anchor_MeV'],3),'pull',round(c['pull'],2))
