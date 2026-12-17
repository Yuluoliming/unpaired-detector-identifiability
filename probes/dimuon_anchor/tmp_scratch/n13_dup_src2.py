
import json,yaml,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
val={}
for r in cr['results']:
    if r.get('computed') is not None: val.setdefault(r['quantity'],r['computed'])
for q in ['train12_slope','train_hist_slope','closure_median_pct','unc_median_pct','closure_seed_pct','unc_median_seed_pct','theta0_a0_pct','truth_constant_term_pct','z_voigt_min','z_table_voigt_0','z_voigt_max','z_table_voigt_2','per_event_rebuilt_low_e6','per_event_rebuilt_percent_pct','psi2s_med_hist','out_med_hist','cm_bins_high','gated_n','closure_psi2s_n','constant_pct']:
    print('###',q,'=',val.get(q));print(json.dumps(qs[q].get('source'),ensure_ascii=False))
