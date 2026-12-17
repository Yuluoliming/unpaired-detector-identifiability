import json,math
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json'))
w=p=0
for r in d['per_bin']:
 wr=math.log(r['sigma_sim']/r['sigma_meas'])**2
 pr=((r['mu_sim']-r['mu_meas'])/0.045)**2
 w+=wr;p+=pr
 print(r['ieta'],r['ipt'],'w %.3e p %.3e mu_dev %.4f'%(wr,pr,r['mu_sim']-r['mu_meas']))
print('sum',w,p,w+p)
