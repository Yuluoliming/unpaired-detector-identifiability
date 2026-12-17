
import json,yaml
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
for q in ['train12_slope','train_hist_slope','psi2s_med_hist','out_med_hist','closure_median_pct','unc_median_pct','closure_seed_pct','unc_median_seed_pct','per_event_rebuilt_low_e6','per_event_rebuilt_percent_pct','closure_data_gate','per_event_fit_events','z_voigt_min','z_table_voigt_0','z_voigt_max','z_table_voigt_2','theta0_a0_pct','truth_constant_term_pct']:
    print('###',q)
    print(json.dumps(qs[q],ensure_ascii=False,indent=1))
