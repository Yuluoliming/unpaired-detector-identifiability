import json
k3 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json'))
for st, node in k3['resonances'].items():
    print(st, 'chosen', node['chosen'], 'literal', node.get('literal_choice_by_rule'), 'dev', node.get('deviation_applied'))
    for k,v in node.items():
        if 'per_cpu' in k or 'min16' in k or 'min12' in k:
            print('   ', k, v)
    run = node['runs'].get(node['chosen'])
    if run: print('    chosen run keys', {k: run[k] for k in run if 'per_cpu' in k or k in ('wall_s','n_anchor_window','min16','min16_attaining_cells')})