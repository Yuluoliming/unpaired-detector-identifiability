import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json'))
for k,v in d['fisher5'].items():
 print(k,'fixed a0',v['fixed_rho']['a0_marg_pct_rho_fixed'],'free a0',v['free_rho']['a0_marg_pct_rho_free'],'null',v['null_vec'],'null_eig',v['null_eig'],'cond',v['cond'])
print('six',d['fisher6_fitted']['a0_marg_pct_rho_free'],d['fisher6_fitted']['cond_F'],d['fisher6_fitted']['null_eig'])
print('six null raw',d['fisher6_fitted']['null_vec_raw'])
print('fixed',d['fixed_total'])
for k,v in d['profile'].items(): print(k,v['a0_range_pct'],v['a0_dchi2_le1_pct'],v['a0_at_sigma_c_zero_pct'],v['a0_at_sigma_c_max_pct'])
