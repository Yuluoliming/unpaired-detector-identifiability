
import json,yaml
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
cnt={}
for o in mp['occurrences']: cnt[o['quantity']]=cnt.get(o['quantity'],0)+1
for q in ['train12_slope','train_hist_slope','theta0_a0_pct','truth_constant_term_pct','closure_median_pct','unc_median_pct','closure_seed_pct','unc_median_seed_pct','z_voigt_min','z_table_voigt_0','z_voigt_max','z_table_voigt_2','psi2s_med_hist','out_med_hist']:
    print(q,cnt.get(q,0))
