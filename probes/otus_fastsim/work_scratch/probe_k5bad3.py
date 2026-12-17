import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
for st in ('jpsi','psi2s','ups1s'):
    print('=====', st)
    for side, sn in k5['peaks'][st]['sides'].items():
        s = sn['summary']
        print(' side', side, 'n_cells_with_pull', s['n_cells_with_pull'], 'n_ge3', s['n_cells_abs_pull_ge_3'])
        for q, lst in s['cells_abs_pull_ge_3'].items():
            if lst:
                print('   ', q, [(e['cell'], round(e['pull'],3)) for e in lst])