import yaml, json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for q in ['n_params_network','paired_pass_diff','full_raw_data_iqr','z_gen_peak_gev','closure_data_gate','cm_bound_pct','peak_shift_vertex_mev']:
    print('---',q)
    print(json.dumps(m['quantities'][q],ensure_ascii=False,indent=1)[:800])
