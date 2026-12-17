import json, numpy as np, os
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json'))
g=d['generation']
print('gen keys', list(g.keys()))
print('gen donor', json.dumps(g['donor'], indent=1))
print('gen seeds', g['seeds'], 'n_sel', g['n_selected_pairs'], 'sum_sel_w', g['sum_selected_weight'], 'n_os', g['n_os'])
print('gen embed_diag', {k:g['embed_diag'][k] for k in ('n_pairs','n_selected','n_peak','n_sideband','n_out_of_grid','n_outside_region_cells')})
for tag in ('comparison_gen_donor','comparison_reco_donor'):
    c=d[tag]
    print(tag,'combined rel', {k:round(v,6) for k,v in c['rel'].items() if k.startswith('rel')})
    print('  O params', [round(v,6) for v in c['O']['params']], 'chi2/ndf', c['O']['chi2_ndf'], 'conv', c['O']['converged'], 'bound', c['O']['at_bound'])
    print('  E params', [round(v,6) for v in c['E']['params']], 'chi2/ndf', c['E']['chi2_ndf'], 'conv', c['E']['converged'], 'bound', c['E']['at_bound'])
print('per-cell diff:')
for cell,v in d['per_cell_gen_minus_reco_pp'].items():
    print(' ', cell, {k:(round(x,4) if isinstance(x,float) else x) for k,x in v.items()})
zc=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_gendor_nominal.npz')
print('ntuple keys', zc.files, {k:(str(zc[k].dtype),zc[k].shape) for k in zc.files})
print('size MB', os.path.getsize('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_gendor_nominal.npz')/1e6)
print('wall total/gen', d['wall_s'], d['wall_generation_s'])