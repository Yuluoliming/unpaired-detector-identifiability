import json,numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json'))
print(json.dumps(d['premise'],indent=1))
for k,v in d['fisher5'].items():
 print(k, 'eig',v['free_rho']['eigvals'], 'null',v['free_rho']['null_vec_v0_normalised'], 'a0',v['free_rho']['a0_marg_pct_rho_free'])
print('fisher6',json.dumps(d['fisher6_fitted'],indent=1)[:2000])
