import json, os
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/B0e__val.json'))
b=d['evaluations']['B']
print('B0e val C1', b['evaluation']['C1']['summary']['n_cells_exceed_f3'], b['evaluation']['C1']['summary']['n_cells_exceed_f5'])
print('B0e C2', b['evaluation']['C2']['summary']['n_groups_pass'], 'C3', b['evaluation']['C3']['summary']['n_cells_exceed'])
print('B0e C4', b['evaluation']['C4']['summary']['z_median'], b['evaluation']['C4']['summary']['z_max'], b['evaluation']['C4']['summary']['n_cells_abs_z_gt_3'])
for m in ('B0','B0phi'):
    d=json.load(open(f'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/{m}__val.json'))
    b=d['evaluations']['B']; s=b['evaluation']
    print(m,'val',s['C1']['summary']['n_cells_exceed_f3'],s['C1']['summary']['n_cells_exceed_f5'],s['C2']['summary']['n_groups_pass'],s['C3']['summary']['n_cells_exceed'],round(s['C4']['summary']['z_median'],4),round(s['C4']['summary']['z_max'],4),s['C4']['summary']['n_cells_abs_z_gt_3'])
# J1 json key check
j=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J1_onnx_feasibility.json'))
print('J1 keys', list(j.keys())[:12])

