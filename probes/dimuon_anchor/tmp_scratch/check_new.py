import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
qs=['family_advantage_ratio','roundtrip_bound','pair_pt_median','muon_pt_truth','muon_pt_rebuilt_high','median_anchor_err_pct','anchor_err_min_pct','anchor_err_max_pct','n_cells_gt2pct','err_meas_gt2_min','err_meas_gt2_max','cond_npz_measured','z_excess_vs_807_pct','cm_bins_high','cm_pass_high','cm_pass_low','cm_bins_low','cm_shift_jpsi_mev','dataset_size_gb','dataset_n_shards','n_pairs','n_recorded_values','injection_width_high','injection_width_rise_controlled','z_model_over_data_min','z_model_over_data_max','n_cells_3p5_5','range_3p5','range_5','n_cells_40_200','range_40','range_200','n_unevaluated_slice','cm_total_slices']
for r in d['results']:
 if r['quantity'] in qs: print(r['quantity'],r['text'],r['status'],r['computed'],r['line'])
