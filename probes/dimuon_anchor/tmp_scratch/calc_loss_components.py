import json, math
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json'))
rows=r['per_bin']
w=sum(math.log(x['sigma_sim']/x['sigma_meas'])**2 for x in rows)
p=sum(((x['mu_sim']-x['mu_meas'])/0.045)**2 for x in rows)
print('n',len(rows),'width',w,'peak',p,'sum',w+p,'per12',(w+p)/12)
print('final_loss',r['final_loss'])
# using per-bin sigma ratio median abs
vals=[abs(x['sigma_sim']/x['sigma_meas']-1) for x in rows]
print('median abs',sorted(vals)[len(vals)//2], 'max',max(vals))
