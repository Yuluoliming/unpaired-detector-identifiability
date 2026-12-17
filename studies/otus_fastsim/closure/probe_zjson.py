
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json'))
print('status', d.get('status'), 'wall', d.get('wall_s'))
print('steps', len(d['steps']), 'order', d.get('step_order'))
miss=[s for s in d.get('step_order',[]) if s not in d['steps']]
print('missing', miss)
for s in ('Z4_oldkernel','Z4'):
    e=d['steps'].get(s,{})
    f=e.get('fit_0p02') or {}
    print(s, 'mu',f.get('mu'),'sig',f.get('sigma'),'chi2',f.get('chi2_ndf'))
print('s_scan keys', list((d.get('s_scan') or {}).keys()))
print('old_kernel_variant', json.dumps(d.get('old_kernel_variant'))[:400])
print('stop_conditions', json.dumps(d.get('stop_conditions'))[:600])
print('bootstrap', 'yes' if d.get('bootstrap') else d.get('bootstrap'))
