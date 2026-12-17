import json,numpy as np
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json',encoding='utf-8'))
fh=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json',encoding='utf-8'))
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',encoding='utf-8'))
old={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['neural'][r]}
fs={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['roch-full'][r]}
fhist={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in fh['regions'][r]}
hr={(r,x['ieta'],x['ipt']):x for r,blk in h['regions'].items() for x in blk.get('rows',[])}
sr={(x['region'],x['ieta'],x['ipt']):x for x in s['rows']}
keys=sorted(fs)
for arm in ('hist','soft'):
 pn=[];pf=[];dm=[]
 for k in keys:
  if arm=='hist':
   n=old[k]; ab=float(n['abs_log_ratio']); npas=bool(n['pass']); f=fhist[k]
  else:
   ratio=sr[k]['sigma_sim_soft_MeV']/hr[k]['sigma_data_MeV']; ab=abs(np.log(ratio)); npas=abs(ratio-1)<=0.1; f=fs[k]
  pn.append(npas); pf.append(bool(f['pass'])); dm.append(ab**2-float(f['abs_log_ratio'])**2)
 pn=np.array(pn);pf=np.array(pf);dm=np.array(dm)
 for label,arr,sign in (('pass',pn.astype(float)-pf.astype(float),1),('mse',dm,1)):
  rng=np.random.default_rng(20261031)
  boots=np.array([rng.choice(arr,size=len(arr),replace=True).mean() for _ in range(20000)])
  print(arm,label,'med',round(float(np.median(boots)),8),'ci',np.percentile(boots,[2.5,97.5]),'frac<0',float(np.mean(boots<0)))
