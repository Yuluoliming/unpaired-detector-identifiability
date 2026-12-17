
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d1 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json'))
dm = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'))
deltas = d1['z_bin_by_bin_data_minus_mc']
mc = {(b['category'],b['role'],b['eta_idx'],b['phi_idx']): b for b in dm['bins']}
rows=[]
for d in deltas:
    b=mc[(d['category'],d['role'],d['eta_idx'],d['phi_idx'])]
    diff=d['dmm_data']-b['dmm']; err=float(np.hypot(d['dmm_data_err'],b['dmm_err']))
    rows.append((abs(diff),diff,err,diff/err,d['category'],d['role'],d['eta_idx'],d['phi_idx'],d['phi_lo'],d['phi_hi']))
rows.sort(reverse=True)
print('top 8 corrected |diff|:')
for r in rows[:8]:
    print('  |d|=%.6e diff=%.6e pull=%.1f cat=%s role=%s eta=%d phi=%d [%.3f,%.3f]'%(r[0],r[1],r[3],r[4],r[5],r[6],r[7],r[8],r[9]))
end=[r for r in rows if r[7] in (0,11)]
print('endpoint max:',end[0][:8])
# forward eta3 only
f=[r for r in rows if r[6]==3]
print('eta3 max:',f[0][:8])
# corrected mean diffs and per-eta
for role in ('plus','minus'):
    for e in range(4):
        rs=[(d['dmm_data']-mc[(d['category'],d['role'],e,d['phi_idx'])]['dmm'],float(np.hypot(d['dmm_data_err'],mc[(d['category'],d['role'],e,d['phi_idx'])]['dmm_err']))) for d in deltas if d['role']==role and d['eta_idx']==e]
        w=np.array([1/x[1]**2 for x in rs]); v=np.array([x[0] for x in rs])
        print('mean',role,e,float(np.sum(v*w)/np.sum(w)))
# mean amplitudes by sign
amp={(r['group'],r['role'],r['eta_idx']):r for r in d1['amplitude_by_eta']}
mp=np.mean([amp[('z_mc',r,3)]['A'] for r in ('plus','minus')])
mn=np.mean([amp[('z_mc',r,0)]['A'] for r in ('plus','minus')])
dp=np.mean([amp[('z',r,3)]['A'] for r in ('plus','minus')])
dn=np.mean([amp[('z',r,0)]['A'] for r in ('plus','minus')])
print('MC pos/neg %.4f, data pos/neg %.4f'%(mp/mn,dp/dn))
# endpoints corrected diffs for phi0/phi11 per eta
for e in range(4):
    for ph in (0,11):
        rr=[r for r in rows if r[6]==e and r[7]==ph][0]
        print('eta',e,'phi',ph,'diff %.3e'%rr[1])
