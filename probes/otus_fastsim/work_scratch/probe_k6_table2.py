import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
for st in ['jpsi','psi2s','ups1s']:
    r = k6['resonances'][st]
    print('=====', st)
    for p in r['pooled']:
        dm = p['dmu_over_mu']; ds = p['dsigma_over_sigma']
        print('  tier %-12s n %6d/%6d neff %8.1f/%8.1f dmuA %+.4e+-%.2e dmuB %+.4e+-%.2e dsgA %+.4e+-%.2e dsgB %+.4e+-%.2e' % (p['tier'], p['n_pairs_noFSR'], p['n_pairs_FSR'], p['n_eff_noFSR'], p['n_eff_FSR'], dm['modelA']['value'], dm['modelA']['err_indep'], dm['modelB']['value'], dm['modelB']['err_indep'], ds['modelA']['value'], ds['modelA']['err_indep'], ds['modelB']['value'], ds['modelB']['err_indep']))
    for model in ['modelA','modelB']:
        vmu = []; vsg = []
        for c in r['cells']:
            a = c['dmu_over_mu'][model]; b = c['dsigma_over_sigma'][model]
            if a['value'] is not None: vmu.append((a['value'], c['label'], c['status']))
            if b['value'] is not None: vsg.append((b['value'], c['label'], c['status']))
        print('  ', model, 'mu n=%d' % len(vmu), 'min %+.4e (%s,%s)' % min(vmu), 'max %+.4e (%s,%s)' % max(vmu))
        print('  ', model, 'sg n=%d' % len(vsg), 'min %+.4e (%s,%s)' % min(vsg), 'max %+.4e (%s,%s)' % max(vsg))
    print('  cells:')
    for c in r['cells']:
        a = c['dmu_over_mu']; b = c['dsigma_over_sigma']
        print('   %-5s %-15s nw %6d/%6d neff %8.1f/%8.1f dmuA %s dmuB %s dsgA %s dsgB %s' % (c['label'], c['status'], c['n_window_noFSR'], c['n_window_FSR'], c['n_eff_noFSR'], c['n_eff_FSR'],
              ('%+.3e'%a['modelA']['value']) if a['modelA']['value'] is not None else 'NA', ('%+.3e'%a['modelB']['value']) if a['modelB']['value'] is not None else 'NA',
              ('%+.3e'%b['modelA']['value']) if b['modelA']['value'] is not None else 'NA', ('%+.3e'%b['modelB']['value']) if b['modelB']['value'] is not None else 'NA'))