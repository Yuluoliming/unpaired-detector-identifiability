import json
v2=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json',encoding='utf-8'))
print('V2 settings', json.dumps(v2['settings'],indent=1)[:1200])
print('V2 estimator', json.dumps(v2['estimator'],indent=1)[:600])
print('V2 jpsi final', v2['states']['jpsi'].get('final'))
print('V2 psi2s final', v2['states']['psi2s'].get('final'))
print('V2 blocked_states', v2.get('blocked_states'))
print('V2 dt keys', {k:list(v.keys()) for k,v in v2['data_tables'].items()})
for st in ('jpsi','psi2s'):
    dt=v2['data_tables'][st]
    print(st,'n_cells',dt.get('n_cells'),'n_fitted',dt.get('n_fitted'),'n_skipped',dt.get('n_skipped'),'at_bound_cells',dt.get('at_bound_cells'))
print('V2 wall', v2.get('wall_s'))
v6=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
for r in ('jpsi','psi2s','ups1s','z'):
    d=v6['regions'][r]; print(r, 'cells_usable',d['cells_usable'],'min_peak',d['min_peak_pairs_per_cell'],'max_peak',d['max_peak_pairs_per_cell'],'max_kept',d['max_peak_pairs_kept_per_cell'],'n_eff_min',d['n_eff_min'],'sb_total',d['sideband_pairs_total'],'wall',round(d['wall_s'],1),'out_grid',d['n_pairs_out_of_grid'])
    print('  dropped', d['n_pairs_dropped_in_skipped_cells'], 'blocked', d['blocked_cell_reason_codes'])