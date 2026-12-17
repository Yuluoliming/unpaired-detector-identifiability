
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d1 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json'))
dm = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'))
deltas = d1['z_bin_by_bin_data_minus_mc']
mc_idx = {(b['category'],b['role'],b['eta_idx'],b['phi_idx']): b for b in dm['bins']}
# order check
for cat,role in (('a','plus'),('b','minus')):
    rows=[b for b in dm['bins'] if b['category']==cat and b['role']==role and b['phi_idx']==0]
    print(cat,role,'eta order for phi0:',[b['eta_idx'] for b in rows])
# corrected stats
rows=[]
for d in deltas:
    b=mc_idx[(d['category'],d['role'],d['eta_idx'],d['phi_idx'])]
    e=float(np.hypot(d['dmm_data_err'],b['dmm_err']))
    diff=d['dmm_data']-b['dmm']
    rows.append(dict(d=d,b=b,diff=diff,pull=diff/e))
pulls=np.array([r['pull'] for r in rows]); diffs=np.array([r['diff'] for r in rows])
print('corrected n_abs_gt_1e-3:',int(np.sum(np.abs(diffs)>1e-3)),'/96')
k=int(np.argmax(np.abs(diffs)))
r=rows[k]
print('corrected max row:',{kk:r['d'][kk] for kk in ('category','role','eta_idx','phi_idx','phi_lo','phi_hi')},'diff',r['diff'],'data',r['d']['dmm_data'],'mc',r['b']['dmm'],'pull',r['pull'])
# reported row
for r in rows:
    if r['d']['category']=='b' and r['d']['role']=='minus' and r['d']['eta_idx']==0 and r['d']['phi_idx']==11:
        print('reported bin: data',r['d']['dmm_data'],'reported dmm_mc',r['d']['dmm_mc'],'correct eta0 mc',r['b']['dmm'],'eta3 mc',mc_idx[('b','minus',3,11)]['dmm'],'corrected diff',r['diff'])
# per-eta weighted mean corrected
for role in ('plus','minus'):
    for e in range(4):
        rs=[r for r in rows if r['d']['role']==role and r['d']['eta_idx']==e]
        w=np.array([1/r['diff_err']**2 for r in rs]) if False else np.array([1/(np.hypot(r['d']['dmm_data_err'],r['b']['dmm_err']))**2 for r in rs])
        vals=np.array([r['diff'] for r in rs])
        print('corrected mean diff',role,e,float(np.sum(vals*w)/np.sum(w)))
# reported summary
print('reported summary:',json.dumps(d1['summary']['z_data_mc'],indent=1)[:800])
# ratio of means
amp={(r['group'],r['role'],r['eta_idx']):r for r in d1['amplitude_by_eta']}
mc_mean=np.mean([amp[('z_mc',r,e)]['A'] for r in ('plus','minus') for e in (0,3)])
d_mean=np.mean([amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)])
print('forward amplitude means mc,data,ratio:',mc_mean,d_mean,mc_mean/d_mean)
rat=[amp[('z_mc',r,e)]['A']/amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)]
print('mean of forward ratios',np.mean(rat))
# alt ratios
alt={(r['group'],r['role'],r['eta_idx']):r['A_alt_model'] for r in d1['amplitude_by_eta']}
for r in ('plus','minus'):
    for e in range(4):
        print('alt ratio',r,e,alt[('z_mc',r,e)]/alt[('z',r,e)])
# data A significance
for r in ('plus','minus'):
    for e in range(4):
        a=amp[('z',r,e)]
        print('data A/sigma',r,e,a['A']/a['A_err'])
