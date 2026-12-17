import json,numpy as np
from math import comb
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json',encoding='utf-8'))
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',encoding='utf-8'))
fam={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['roch-full'][r]}
old={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['neural'][r]}
hr={(r,x['ieta'],x['ipt']):x for r,blk in h['regions'].items() for x in blk.get('rows',[])}
sr={(x['region'],x['ieta'],x['ipt']):x for x in s['rows']}
keys=sorted(fam)
for seed,nb in [(20261027,4000),(20261031,20000)]:
 for arm in ('soft','hist'):
  pn=[];pf=[];dm=[]
  for k in keys:
   if arm=='hist':
    n=old[k]; ab=float(n['abs_log_ratio']); npas=bool(n['pass'])
   else:
    ratio=sr[k]['sigma_sim_soft_MeV']/hr[k]['sigma_data_MeV']; ab=abs(np.log(ratio)); npas=abs(ratio-1)<=0.1
   pn.append(npas); pf.append(bool(fam[k]['pass'])); dm.append(ab**2-float(fam[k]['abs_log_ratio'])**2)
  pn=np.array(pn);pf=np.array(pf);dm=np.array(dm)
  rng=np.random.default_rng(seed); dp=[];ds=[]
  for _ in range(nb):
   idx=rng.integers(0,len(keys),len(keys))
   dp.append(pn[idx].mean()-pf[idx].mean()); ds.append(dm[idx].mean())
  dp=np.array(dp);ds=np.array(ds)
  print(seed,nb,arm,'pass med',np.median(dp),'ci',np.percentile(dp,[2.5,97.5]),'frac<0',np.mean(dp<0),'frac>0',np.mean(dp>0),'mse med',np.median(ds),'ci',np.percentile(ds,[2.5,97.5]),'frac<0',np.mean(ds<0))
