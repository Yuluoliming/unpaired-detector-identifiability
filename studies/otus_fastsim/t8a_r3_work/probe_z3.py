# -*- coding: utf-8 -*-
import json, sys, os
sys.stdout.reconfigure(encoding='utf-8')
z = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json', encoding='utf-8'))
print('status', z['status'], 'wall', z.get('wall_s'))
for name in z['step_order']:
    st = z['steps'].get(name)
    if not st:
        print('%-16s MISSING' % name); continue
    if 'error' in st:
        print('%-16s FAILED %s' % (name, str(st.get('error'))[:80])); continue
    f = st.get('fit_0p02') or {}
    print('%-16s mu=%.6f sig=%.6f chi2=%.2f n=%d' % (name, f.get('mu',float('nan')), f.get('sigma',float('nan')), f.get('chi2_ndf',float('nan')), (st.get('run') or {}).get('n_entries',0)))
print('has bootstrap:', 'bootstrap' in z and z['bootstrap'] is not None)
