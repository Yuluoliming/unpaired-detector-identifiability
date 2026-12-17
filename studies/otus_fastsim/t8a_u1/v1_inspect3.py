import json
J=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
def cells_meas(v):
    s=set()
    for e in J['variants'][v]['entries']:
        if e.get('status')=='measured': s.add((e['state'],e['side'],e['cell']))
    return s
co=cells_meas('original'); cf=cells_meas('filter_only'); cb=cells_meas('both')
print('cells measurable: original',len(co),'filter_only',len(cf),'both',len(cb))
lost=sorted(co-cf)
print('cells measurable in original but NOT in filter_only:',len(lost))
for x in lost: print('  ',x)
regained=sorted(cf-co)
print('regained in filter_only:',regained)
print('filter_only == both measurable sets:', cf==cb)
print()
print('ge3 entries in both (all_states):')
for e in J['variants']['both']['entries']:
    if e.get('status')=='measured' and abs(e['pull'])>=3:
        print('  %s/%s/%s %s %s pull=%.4f err_ref=%.3g err_boot=%.3g ratio=%.2f' % (e['state'],e['side'],e['cell'],e['model'],e['quantity'],e['pull'],e['err_ref'],e['err_bias_used'],e['err_bias_used']/e['err_bias']))
print()
print('ge3 entries in bootstrap_only:')
for e in J['sensitivity']['bootstrap_only'].get('entries', []):
    if e.get('status')=='measured' and abs(e['pull'])>=3:
        print('  ',e['state'],e['side'],e['cell'],e['model'],e['quantity'],round(e['pull'],3))
print()
print('sensitivity keys:', sorted(J['sensitivity'].keys()))
print('sensitivity bootstrap_only keys:', sorted(J['sensitivity']['bootstrap_only'].keys()))
print('sensitivity filter_fsr keys:', sorted(J['sensitivity']['filter_fsr'].keys()))
print()
print('fallback cells (reps_used=100):')
for c in J['bootstrap']['cells']:
    if c.get('reps_used')==100: print('  ',c['state'],c['side'],c['cell'],'elapsed_s',c.get('elapsed_s'),'timed_out_200',c.get('timed_out_200'),'summary models:',[m for m in (c.get('summary') or {})])
print('driver runtime_s:', J.get('runtime_s'))