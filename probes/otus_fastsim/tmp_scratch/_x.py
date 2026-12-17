import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/B0__val.json'))
e=d['evaluations']['B']
out={'git':d.get('git'),'n_rows':e['n_rows'],'n_a':e['n_a'],'n_b':e['n_b'],
 'C1':[e['evaluation']['C1']['summary']['n_cells_exceed_f3'],e['evaluation']['C1']['summary']['n_cells_exceed_f5']],
 'C2':e['evaluation']['C2']['summary']['n_groups_pass'],
 'C3':e['evaluation']['C3']['summary']['n_cells_exceed'],
 'C4':[e['evaluation']['C4']['summary']['z_median'],e['evaluation']['C4']['summary']['z_max'],e['evaluation']['C4']['summary']['n_cells_abs_z_gt_3']],
 'total':d.get('timing_seconds',{}).get('total')}
print(json.dumps(out,indent=1))
