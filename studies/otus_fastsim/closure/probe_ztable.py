
import json
z=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json'))
o=z['steps']['O']['fit_0p02']
print('O mu %.6f sig %.6f chi2 %.2f' % (o['mu'],o['sigma'],o['chi2_ndf']))
for s in z['step_order']:
    f=z['steps'][s].get('fit_0p02') or {}
    if not f: print(s,'FAILED'); continue
    print('%-20s mu %10.5f sig %8.5f relsig %+7.3f%% chi2 %8.2f n %d' % (s, f['mu'], f['sigma'], 100*(f['sigma']/o['sigma']-1), f['chi2_ndf'], z['steps'][s]['run']['n_entries']))
print('--- s_scan')
print(json.dumps(z['s_scan']['Z4_s_pm_0p1'], indent=1)[:700])
ss=z['s_scan']['Z4']
print(json.dumps({k:(v if not isinstance(v,dict) else {kk:v[kk] for kk in list(v)[:4]}) for k,v in list(ss.items())[:3]}, indent=1)[:800])
print('keys Z4', list(ss))
print('dth split', json.dumps(z['s_scan']['dth_vs_energy_split_at_s_minus_1'], indent=1)[:600])
