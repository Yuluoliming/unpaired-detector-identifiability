import json
J=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
hb=J['headline']
print('headline keys:', sorted(hb.keys()))
s=hb['requested_three_conventions']['original']['all_states']
print('original all_states keys:', sorted(s.keys()))
for sc in ('all_states','jpsi_psi2s','jpsi_psi2s_ipt0','jpsi_psi2s_ipt_le1'):
    for v in ('original','filter_only','both'):
        d=hb['requested_three_conventions'][v][sc]
        print(sc, v, 'n_meas', d.get('n_measured'), 'n_ge3', d.get('n_abs_pull_ge_3'), 'exp', {k:x for k,x in d.items() if 'expected' in k})
print()
for v in ('original','filter_only','both','filter_fsr','bootstrap_only'):
    ents=[e for e in J['variants'][v]['entries']] if v in J['variants'] else J['sensitivity'][v]['entries']
    cells_meas=set(); cells_all=set(); gated=[]
    for e in ents:
        key=(e['state'],e['side'],e['cell']); cells_all.add(key)
        if e.get('status')=='measured': cells_meas.add(key)
    gated=sorted(cells_all-cells_meas)
    print(v, 'entries', len(ents), 'cells_all', len(cells_all), 'cells_meas', len(cells_meas), 'gated_cells', len(gated))
    print('   gated:', gated)
print()
for v in ('both',):
    ge3=[(e['state'],e['side'],e['cell'],e['model'],e['quantity'],round(e['pull'],3)) for e in J['variants'][v]['entries'] if e.get('status')=='measured' and abs(e['pull'])>=3]
    print(v,'ge3 entries:',len(ge3))
    for g in ge3: print('  ',g)
print()
print('100rep cells:')
for c in J['bootstrap']['cells']:
    if c.get('reps_used')==100: print('  ',c['state'],c['side'],c['cell'],'elapsed_s',c.get('elapsed_s'),'timed_out_200',c.get('timed_out_200'))
print('status',J['status'],'fallbacks',J['bootstrap']['n_100rep_fallbacks'],'wall_s',J['bootstrap']['wall_s'])