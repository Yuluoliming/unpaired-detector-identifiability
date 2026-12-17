import numpy as np, json
z=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
print(z.files)
for k in z.files:
    a=z[k]
    print(k,a.shape,a.dtype, a[:3] if a.ndim==1 else '')
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
j=s['regions']['jpsi']
print('n_pairs',s['n_pairs'],'inclusive n',j['inclusive']['n_window'],'fit',{k:j['inclusive']['fit'][k] for k in ['mu','sigma','yield_events']})
print('slices',len(j['slices']))
for r in j['slices']:
    print(r['abseta'],r['apt'],int(r['n_window']),round(r['fit']['sigma']*1000,2),round(r['fit']['yield_events'],1),r.get('usable'))
