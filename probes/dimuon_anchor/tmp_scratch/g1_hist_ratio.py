import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json'))
ser=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
net={(r['region'],r['ieta'],r['ipt']):r for r in ser['rows']}
rows=d['hist']['representative_cells']
fam={(r['region'],r['ieta'],r['ipt']):r['hist_fit'] for r in rows}
common=[k for k in fam if k in net]
fm=np.array([fam[k] for k in common]); nm=np.array([net[k]['ratio_fit_fit'] for k in common])
fl=np.abs(np.log(fm)); nl=np.abs(np.log(nm))
delta=nl**2-fl**2
rng=np.random.default_rng(20261031)
boot=np.array([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(20000)])
ci=np.percentile(boot,[2.5,97.5])
perm=np.array([(rng.choice([-1.,1.],size=len(delta))*delta).mean() for _ in range(20000)])
p=float((np.abs(perm)>=abs(delta.mean())).mean())
print('n',len(delta),'mean_fam',fl.mean()**0*0+np.mean(fl**2),'mean_net',np.mean(nl**2))
print('ratio',np.mean(nl**2)/np.mean(fl**2),'delta',delta.mean(),'ci',ci,'p',p)
print('family pass',int(np.sum(np.abs(fm-1)<=.1)),'net pass',int(np.sum(np.abs(nm-1)<=.1)))
