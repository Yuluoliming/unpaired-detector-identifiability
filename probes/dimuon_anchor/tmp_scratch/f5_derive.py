import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
train={tuple(x['cell'][1:]) for x in d['train12_rows']}
rows=[r for r in d['rows']]
for arm in ['ratio_soft_fit','ratio_fit_fit']:
 ins=[r for r in rows if (r['ieta'],r['ipt']) in train]
 out=[r for r in rows if (r['ieta'],r['ipt']) not in train]
 print(arm,'in',len(ins),sum(abs(r[arm]-1)<=0.1 for r in ins),'out',len(out),sum(abs(r[arm]-1)<=0.1 for r in out))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json'))
print('bench jpsi cells',[(c['ieta'],c['ipt']) for c in b['cells']['constant']['jpsi']])
print('bench psi2s',[(c['ieta'],c['ipt']) for c in b['cells']['constant']['psi2s']])
print('bench ups',[(c['ieta'],c['ipt']) for c in b['cells']['constant']['ups1s']])
