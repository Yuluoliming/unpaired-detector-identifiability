import torch
a=torch.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt',map_location='cpu')
b=torch.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_history.pt',map_location='cpu')
sa=a['state_dict']; sb=b['state_dict']
print(a.get('arch')); print(b.get('arch'))
mx=0; n=0
for k in sa:
 if k in sb:
  d=(sa[k].float()-sb[k].float()).abs().max().item()
  if d>mx: mx=d; mk=k
  if d>1e-9: n+=1
print('maxdiff',mx,mk,'n_diff',n,'keys',len(sa),len(sb))
