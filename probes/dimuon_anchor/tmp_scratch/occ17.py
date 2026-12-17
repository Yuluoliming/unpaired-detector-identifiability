# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for occ in d['occurrences']:
    if occ.get('quantity') in ('z_peak_diff_pct','z_pdg_offset_pct','peak_shift_vertex_mev','per_cell_fwhm_over_sigma','fwhm_data_raw_69p9','mcnemar_p','power_delta','power_slices','nuisance_pass_spread','mass_window_low','mass_window_high','truth_band_confidence_pct','truth_band_low_pct','truth_band_high_pct','pythia_version'):
        print(occ.get('quantity'),'|',occ.get('text'),'|',occ.get('round'),'|',occ.get('anchor')[:90])
