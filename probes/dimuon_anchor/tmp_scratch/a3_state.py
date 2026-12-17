import torch,json
for f in ('neural_response_v26_meanlim.pt','neural_response_v26_history.pt'):
 a=torch.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'+f,map_location='cpu')['state_dict']
 print(f,'f_tail_max',a['f_tail_max'].item(),'sig_hi',a['sig_hi'].tolist(),'mu_max',a['mu_max'].tolist(),'sig_lo',a['sig_lo'].tolist())
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json'))
print({k:d[k] for k in d if k not in ('per_bin',)})
