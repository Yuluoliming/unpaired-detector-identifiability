import json, csv, sys, math, time
sys.path.insert(0, 'src')
sys.stdout.reconfigure(encoding='utf-8')
T0 = time.time()
src = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json'
d = json.load(open(src))
cells = {k: v for k, v in d['cells'].items() if isinstance(v, dict) and 'nominal' in v}
rows = []
for label, c in sorted(cells.items(), key=lambda kv: (kv[1]['ieta'], kv[1]['ipt'])):
    nom = c['nominal']
    chi2_ndf = float(nom['chi2_ndf'])
    scale = max(1.0, math.sqrt(chi2_ndf))
    mu = float(nom['params']['mu']); sig = float(nom['params']['sigma'])
    mu_err = float(nom['errors']['mu']); sig_err = float(nom['errors']['sigma'])
    usable = True; reason = ''
    if label == 'e3_p3':
        usable = False; reason = 'no Z peak in this cell (fitted mu=78.06 GeV, below the Z window)'
    rows.append({'label': label, 'ieta': c['ieta'], 'ipt': c['ipt'],
                 'abseta': c['abseta'], 'apt': c['apt'], 'n_window': float(c['n_window']),
                 'mu_MeV': 1e3 * mu, 'mu_err_MeV': 1e3 * mu_err, 'mu_err_scaled_MeV': 1e3 * mu_err * scale,
                 'sigma_MeV': 1e3 * sig, 'sigma_err_MeV': 1e3 * sig_err, 'sigma_err_scaled_MeV': 1e3 * sig_err * scale,
                 'chi2': float(nom['chi2']), 'ndf': int(nom['ndf']), 'chi2_ndf': chi2_ndf,
                 'error_scale': scale, 'converged': bool(nom['converged']),
                 'at_bound': sorted(nom['at_bound'].keys()), 'usable': usable, 'unusable_reason': reason,
                 'narrow_mu_MeV': 1e3 * float(c['narrow']['params']['mu']),
                 'narrow_sigma_MeV': 1e3 * float(c['narrow']['params']['sigma'])})

cols = ['label','ieta','ipt','abseta_lo','abseta_hi','apt_lo','apt_hi','n_window',
        'mu_MeV','mu_err_MeV','mu_err_scaled_MeV','sigma_MeV','sigma_err_MeV','sigma_err_scaled_MeV',
        'chi2','ndf','chi2_ndf','error_scale','converged','at_bound','usable','unusable_reason',
        'narrow_mu_MeV','narrow_sigma_MeV']
with open('D:/otus_program_data/otus_fastsim/anchors/anchors_v2_z.csv','w', newline='') as f:
    w = csv.writer(f); w.writerow(cols)
    for r in rows:
        w.writerow([r['label'], r['ieta'], r['ipt'], r['abseta'][0], r['abseta'][1], r['apt'][0], r['apt'][1],
                    r['n_window'], r['mu_MeV'], r['mu_err_MeV'], r['mu_err_scaled_MeV'],
                    r['sigma_MeV'], r['sigma_err_MeV'], r['sigma_err_scaled_MeV'],
                    r['chi2'], r['ndf'], r['chi2_ndf'], r['error_scale'], r['converged'],
                    ';'.join(r['at_bound']), r['usable'], r['unusable_reason'],
                    r['narrow_mu_MeV'], r['narrow_sigma_MeV']])

doc = {'task': 'T8a-r V3: Z anchor errors scaled by max(1, sqrt(chi2/ndf))',
       'source': src, 'rule': 'sigma_scaled = sigma * max(1, sqrt(chi2_ndf)); model unchanged',
       'n_cells': len(rows), 'n_usable': sum(1 for r in rows if r['usable']),
       'cells': rows, 'wall_s': float(time.time() - T0)}
json.dump(doc, open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json','w'), indent=2)
for r in rows:
    print('%-6s mu %8.2f +- %6.2f -> %6.2f | sig %7.2f +- %5.2f -> %6.2f | scale %.2f usable %s' %
          (r['label'], r['mu_MeV'], r['mu_err_MeV'], r['mu_err_scaled_MeV'], r['sigma_MeV'],
           r['sigma_err_MeV'], r['sigma_err_scaled_MeV'], r['error_scale'], r['usable']))
print('usable', doc['n_usable'], '/', doc['n_cells'], 'wall %.2f s' % doc['wall_s'])