import json, os
E1='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json'
MC='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'
DA='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json'
e=json.load(open(E1)); m=json.load(open(MC)); d=json.load(open(DA))
print('E1 keys:', list(e.keys()))
print('shape_a_b keys:', {k:list(v.keys()) for k,v in e['shape_a_b'].items()})
print('shape z plus 0 keys:', list(e['shape_a_b']['z']['plus']['0'].keys()))
print('shape z plus 0:', json.dumps(e['shape_a_b']['z']['plus']['0'])[:600])
print('amp_by_eta len', len(e['amplitude_by_eta']), 'row:', json.dumps(e['amplitude_by_eta'][0]))
print('summary keys:', list(e['summary'].keys()))
print('z_data_mc keys:', list(e['summary']['z_data_mc'].keys()))
print('z_data_mc sample:', json.dumps(e['summary']['z_data_mc'])[:800])
print('deltas len', len(e['z_bin_by_bin_data_minus_mc']))
print('delta row:', json.dumps(e['z_bin_by_bin_data_minus_mc'][0]))
print('MC keys:', list(m.keys()))
print('MC bins len', len(m['bins']), 'row:', json.dumps(m['bins'][0]))
print('MC ref:', json.dumps(m.get('reference'))[:300])
print('DA keys:', list(d.keys()), 'bins keys', list(d['bins'].keys()))
print('DA z len', len(d['bins']['z']), 'row:', json.dumps(d['bins']['z'][0]))
print('DA z ref:', json.dumps(d.get('reference',{}).get('z',{}))[:300])
print('E1 shape_model:', json.dumps(e.get('shape_model'))[:500])