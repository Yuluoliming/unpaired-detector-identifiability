
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json'))
bins=[(b['ieta'],b['ipt'],b['sigma_meas']*1000) for b in d['per_bin']]
print('n bins',len(bins))
ETA=[0,0.6,1.2,1.8,2.4]; PT=[3.5,5,8,15,40,200]
for ie,ip,s in sorted(bins):
    print('ieta %d (eta %.1f-%.1f)  ipt %d (pT %5.1f-%5.1f)  sigma_meas %.2f MeV'%(ie,ETA[ie],ETA[ie+1],ip,PT[ip],PT[ip+1],s))
