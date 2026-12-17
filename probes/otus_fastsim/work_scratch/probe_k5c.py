import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
for st, node in k5['kinematics'].items():
    print('=====', st, 'region', node['region'])
    for side, sn in node['sides'].items():
        print(' ', side, 'n_biased_region', sn['n_biased_in_region'], 'n_unb_region', sn['n_unbiased_in_region'], 'unb_stored', sn['n_unbiased_stored'], 'frac_removed', round(sn['frac_unbiased_removed_by_storage'],4))
        for var, d in sn['variables'].items():
            ms = d.get('median_shift',{}).get('value')
            print('    %-8s D %.5f p %.4f med_shift %s' % (var, d['D'], d['p_value'], ('%+.4f'%ms) if ms is not None else 'NA'))