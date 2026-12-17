import json
for p in ['v26_meanlim','v29_seed1','v29_seed2','v30_seed4','v30z_fsr','v30z_fsr_s1','v30z_fsr_s2']:
 d=json.load(open(f'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{p}/hist_validation.json',encoding='utf-8'))
 print(p,d['overall_primary']['n_pass'],d['overall_primary'].get('n_slices'))
