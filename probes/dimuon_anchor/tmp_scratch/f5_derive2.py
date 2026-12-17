import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
train={tuple(x['cell'][1:]) for x in d['train12_rows']}
rows=[r for r in d['rows'] if r['region']=='jpsi']
for arm in ['ratio_soft_fit','ratio_fit_fit']:
 ins=[r for r in rows if (r['ieta'],r['ipt']) in train]
 out=[r for r in rows if (r['ieta'],r['ipt']) not in train]
 print(arm,'in',len(ins),sum(abs(r[arm]-1)<=0.1 for r in ins),'out',len(out),sum(abs(r[arm]-1)<=0.1 for r in out))
