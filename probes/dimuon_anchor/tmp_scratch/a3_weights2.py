import torch
a=torch.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt',map_location='cpu')
b=torch.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_history.pt',map_location='cpu')
sa=a['state_dict']; sb=b['state_dict']
print(list(sa)[:8]); print(list(sb)[:8])
common=set(sa)&set(sb); print('common',len(common))
mx=0;mk=''
for k in common:
 d=(sa[k].float()-sb[k].float()).abs().max().item()
 if d>mx: mx=d;mk=k
print('maxdiff',mx,mk)
print('same model?', all(torch.equal(sa[k],sb[k]) for k in common))
