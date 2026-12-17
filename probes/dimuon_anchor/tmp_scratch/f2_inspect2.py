import yaml, json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
q=m['quantities']
for name,v in q.items():
    s=json.dumps(v,ensure_ascii=False)
    if any(x in s for x in ['n_11368_raw','counts_2358_raw','fwhm_data_raw_69p9','z_gen_peak_gev','z_data_peak_gev','per_cell_fwhm_over_sigma','mass_window_low','mass_window_high']):
        print('==',name, json.dumps(v,ensure_ascii=False,indent=1)[:1500])
