import json, numpy as np
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json'))
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json'))
fam={(r['region'],r['ieta'],r['ipt']):r['hist_fit'] for r in p['hist']['representative_cells']}
q8={(c['region'],c['ieta'],c['ipt']):c for c in q['cells']}
common=[k for k in fam if k in q8]
fl=np.abs(np.log(np.array([fam[k] for k in common])))
nl=np.array([q8[k]['neu_abs_log'] for k in common])
delta=nl**2-fl**2
rng=np.random.default_rng(20261031)
perm=np.array([(rng.choice([-1.,1.],size=len(delta))*delta).mean() for _ in range(20000)])
print('n',len(common))
print('mean fam',np.mean(fl**2),'mean neu',np.mean(nl**2),'ratio',np.mean(nl**2)/np.mean(fl**2))
print('delta mean',delta.mean(),'p',(np.abs(perm)>=abs(delta.mean())).mean())
print('delta ci',np.percentile([np.mean(delta[rng.integers(0,len(delta),len(delta))]) for _ in range(4000)],[2.5,97.5]))
