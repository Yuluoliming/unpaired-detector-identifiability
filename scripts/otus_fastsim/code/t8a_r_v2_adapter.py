# -*- coding: utf-8 -*-
"""Build a U4-style fit-table JSON for the V2 onia anchor tables (E-chain sigma source)."""
import json, os
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
src = os.path.join(PROJECT, 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json')
dst = os.path.join(PROJECT, 'D:/otus_program_data/otus_fastsim/anchors/anchors_v2_onia_fits.json')
p = json.load(open(src, encoding='utf-8'))
out = {'task': 'T8a-r V2 adapter', 'source': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json', 'cells': {}}
for state, table in p['data_tables'].items():
    cells = {}
    for label, info in table['cells'].items():
        cells[label] = {
            'ieta': int(info['ieta']), 'ipt': int(info['ipt']),
            'n_window': info.get('n_window'),
            'converged': bool(info.get('converged')),
            'at_bound': info.get('at_bound', []),
            'usable': bool(info.get('usable', info.get('converged') and not info.get('at_bound'))),
            'nominal': info['nominal'],
        }
    out['cells'][state] = cells
json.dump(out, open(dst, 'w', encoding='utf-8'), indent=1)
print(dst, list(out['cells']), {k: len(v) for k, v in out['cells'].items()})