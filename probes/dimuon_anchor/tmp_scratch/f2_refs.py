import yaml,re
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
ids=['mcnemar_p','n_11368_raw','counts_2358_raw','power_delta','power_slices','nuisance_pass_spread','peak_shift_vertex_mev','fwhm_data_raw_69p9','per_cell_fwhm_over_sigma','mass_window_low','mass_window_high','z_gen_peak_gev','z_data_peak_gev','truth_band_confidence_pct','truth_band_low_pct','truth_band_high_pct','pythia_version']
for i in ids:
    refs=[]
    for qid,q in d['quantities'].items():
        if qid==i: continue
        if i in (q.get('expr') or ''): refs.append(qid)
    print(i,'refs',refs)
