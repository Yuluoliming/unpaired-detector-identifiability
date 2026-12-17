
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d1 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json'))
d2 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'))
za = d1['shape_a_b']['z_mc']
print('z_mc plus type/keys:', type(za['plus']).__name__, list(za['plus'].keys()))
print('z_mc minus keys:', list(za['minus'].keys()))
for role in ['plus','minus']:
    print('\n-- shape_a_b z_mc', role)
    for k, row in za[role].items():
        print(' ', k, {kk: (round(v,6) if isinstance(v,float) else v) for kk,v in row.items() if kk in ('eta_lo','eta_hi','A','A_err','phase','chi2_ndf','converged','alt_model')})
print('\n-- amplitude_by_eta z_mc / z rows')
for e in d1['amplitude_by_eta']:
    if e['group'] in ('z','z_mc'):
        print(' %-4s %-6s eta%1d [%5.1f,%5.1f) A=%.6e A_err=%.3e phase=%+.4f chi2_ndf=%7.3f alt=%.6e lt5=%s' % (
            e['group'], e['role'], e['eta_idx'], e['eta_lo'], e['eta_hi'], e['A'], e['A_err'], e['phase'], e['chi2_ndf'], e['A_alt_model'], e['chi2_ndf_lt5']))
entry = d1['z_bin_by_bin_data_minus_mc']
print('\nz_bin_by_bin len:', len(entry), 'keys:', sorted(entry[0].keys()))
print('first entry:', json.dumps(entry[0], ensure_ascii=False))
print('entry[12]:', json.dumps(entry[12], ensure_ascii=False))
print('entry[24]:', json.dumps(entry[24], ensure_ascii=False))
print('entry[48]:', json.dumps(entry[48], ensure_ascii=False))
b = d2['bins']
print('\nE1_fit_mc_z bins[0]:', json.dumps(b[0], ensure_ascii=False, indent=1)[:2500])
print('bins[48]:', json.dumps(b[48], ensure_ascii=False)[:600])
print('bin keys union:', sorted({k for x in b for k in x}))
