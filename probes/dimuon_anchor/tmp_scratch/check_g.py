import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
for c in d['cells'][:3]:
 print(c['ieta'],c['ipt'],'sigma',c['sigma_meas_MeV'],'w',c['w_analytic_MeV'],'G',c['G_a0'],c['G_b'],c['G_eta'],c['G_phi'],'theta0',d['meta']['theta0'])
print('meta theta0',d['meta']['theta0'])
