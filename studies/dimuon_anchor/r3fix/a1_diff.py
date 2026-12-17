import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.v1.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json'))
keys=['meta','matrix','per_cell','per_cell_summary','pass_distribution','chi2','covariance','stability','cross_check_benchmark','cross_check_seed40_summary','training_cells']
for k in keys:
    print(k, 'same' if a[k]==b[k] else 'DIFF')
print('common_mode same' if a['common_mode']==b['common_mode'] else 'common_mode DIFF')
