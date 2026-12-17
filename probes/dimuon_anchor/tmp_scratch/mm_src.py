import yaml, json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for q in ['roundtrip_bound','pair_pt_median','flat_best4_over_floor','flat_median4_over_floor','anchor_err_min_pct','z_excess_vs_807_pct','z_voigt_min','cm_bins_high']:
    print('---',q)
    print(json.dumps(m['quantities'][q],ensure_ascii=False,indent=1))
