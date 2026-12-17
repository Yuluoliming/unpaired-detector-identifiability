import numpy as np, json, os
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz']:
    print('==',p, os.path.exists(p))
    if os.path.exists(p):
        d=np.load(p)
        print(d.files)
        for k in d.files[:6]:
            print(' ',k,d[k].dtype,d[k].shape, float(np.min(d[k])), float(np.max(d[k])))
d=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz')
if 'onia_m' in d.files:
    m=d['onia_m']; print('onia_m n',m.size,'min',m.min(),'max',m.max())
v=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json'))
print(json.dumps(v['comparison']['cz']['rel'],indent=1))
print('O mu/sig',v['comparison']['cz']['O']['pearson']['params'],v['comparison']['cz']['E']['pearson']['params'])
print('O n/sumw',v['comparison']['cz']['O']['n_entries'],v['comparison']['cz']['O']['sum_w'])
print('E n/sumw',v['comparison']['cz']['E']['n_entries'],v['comparison']['cz']['E']['sum_w'])
import shutil
print('free GB', shutil.disk_usage('.').free/1e9)