
import json, hashlib, os, sys
sys.stdout.reconfigure(encoding='utf-8')
os.makedirs('C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t8a_r3_tmp', exist_ok=True)
paths = ['C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json']
for p in paths:
    raw = open(p,'rb').read()
    print('='*20, p, len(raw), 'sha256:', hashlib.sha256(raw).hexdigest())
    d = json.loads(raw)
    print('top keys:', list(d.keys()))
    for k,v in d.items():
        t = type(v).__name__
        extra = ''
        if isinstance(v, dict): extra = ' dictkeys=' + ','.join(list(v.keys())[:15])
        elif isinstance(v, list): extra = ' len=%d first=%s' % (len(v), type(v[0]).__name__ if v else 'None')
        print('  ', k, '::', t + extra)
