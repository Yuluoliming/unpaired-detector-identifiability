import json,numpy as np
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json',encoding='utf-8'))
fh=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json',encoding='utf-8'))
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',encoding='utf-8'))
old={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['neural'][r]}
fam_soft={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in b['cells']['roch-full'][r]}
fam_hist={(r,x['ieta'],x['ipt']):x for r in ('psi2s','ups1s') for x in fh['regions'][r]}
hr={(r,x['ieta'],x['ipt']):x for r,blk in h['regions'].items() for x in blk.get('rows',[])}
sr={(x['region'],x['ieta'],x['ipt']):x for x in s['rows']}
keys=sorted(fam_soft)
for arm in ('hist','soft'):
 pn=[];pf=[];dm=[]
 for k in keys:
  if arm=='hist':
   n=old[k]; ab=float(n['abs_log_ratio']); npas=bool(n['pass']); f=fam_hist[k]
  else:
   ratio=sr[k]['sigma_sim_soft_MeV']/hr[k]['sigma_data_MeV']; ab=abs(np.log(ratio)); npas=abs(ratio-1)<=0.1; f=fam_soft[k]
  pn.append(npas); pf.append(bool(f['pass'])); dm.append(ab**2-float(f['abs_log_ratio'])**2)
 pn=np.array(pn);pf=np.array(pf);dm=np.array(dm)
 rng=np.random.default_rng(20261031); dp=[];ds=[]
 for _ in range(20000):
  idx=rng.integers(0,len(keys),len(keys))
  dp.append(pn[idx].mean()-pf[idx].mean()); ds.append(dm[idx].mean())
 dp=np.array(dp); ds=np.array(ds)
 print(arm,'passes',pn.sum(),pf.sum(),'pass mean',dp.mean(),'med',np.median(dp),'ci',np.percentile(dp,[2.5,97.5]),'netbetter',np.mean(dp>0))
 print('  mse mean',ds.mean(),'med',np.median(ds),'ci',np.percentile(ds,[2.5,97.5]),'netbetter',np.mean(ds<0))
