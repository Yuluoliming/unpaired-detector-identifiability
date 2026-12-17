import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
for st in ['jpsi','psi2s','ups1s']:
    r = k6['resonances'][st]
    print('=====', st, 'n_ev', r['n_events_noFSR'], r['n_events_FSR'], 'seed', r['seed'])
    print(' pooled keys:', list(r.get('pooled', {}).keys()))
    pl = r.get('pooled', {})
    for k,v in (pl.items() if isinstance(pl, dict) else []):
        if isinstance(v, dict):
            print('  pooled', k, list(v.keys())[:8])
            break
    for model in ['modelA','modelB']:
        vmu = []; vsg = []; labels_mu=[]; labels_sg=[]
        for c in r['cells']:
            d = c['dmu_over_mu'][model]
            if d['value'] is not None:
                vmu.append(d['value']); labels_mu.append(c['label'])
            d2 = c['dsigma_over_sigma'][model]
            if d2['value'] is not None:
                vsg.append(d2['value']); labels_sg.append(c['label'])
        print('  ', model, 'mu n=%d min=%.4e at %s max=%.4e at %s' % (len(vmu), min(vmu), labels_mu[vmu.index(min(vmu))], max(vmu), labels_mu[vmu.index(max(vmu))]))
        print('  ', model, 'sg n=%d min=%.4e at %s max=%.4e at %s' % (len(vsg), min(vsg), labels_sg[vsg.index(min(vsg))], max(vsg), labels_sg[vsg.index(max(vsg))]))
    for c in r['cells']:
        if c['status'] in ('ok','low_statistics','degenerate') and c['dmu_over_mu']['modelA']['value'] is not None:
            print('   cell %-5s %-15s nw %6d/%6d neff %8.1f/%8.1f dmuA %+.3e dmuB %+.3e dsgA %+.3e dsgB %+.3e' % (c['label'], c['status'], c['n_window_noFSR'], c['n_window_FSR'], c['n_eff_noFSR'], c['n_eff_FSR'], c['dmu_over_mu']['modelA']['value'], c['dmu_over_mu']['modelB']['value'], c['dsigma_over_sigma']['modelA']['value'], c['dsigma_over_sigma']['modelB']['value']))