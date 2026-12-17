import json, numpy as np
from pathlib import Path
from dimuon_anchor.paths import OUT as OUT_ROOT
def main():
    s=json.load(open(OUT_ROOT / 'ml' / 'matched_pt_jpsi_z_raw.json'))
    GAMMA=2.4952; SIG_NAT=GAMMA/2.355
    rows=[]
    for c in s['cells']:
        j=c['jpsi_fit']; zr=c['z_raw_fit']; zw=c['z_weighted_fit']
        def deconv(sig): return float(np.sqrt(max(sig*sig-SIG_NAT*SIG_NAT,0.0)))
        rows.append({'ieta':c['ieta'],'eta':c['eta'],
            'jpsi_sigma_MeV':j['sigma']*1000,'jpsi_rel':j['rel_sigma'],
            'z_raw_sigma_MeV':zr['sigma']*1000,'z_raw_rel':zr['rel_sigma'],
            'z_weighted_sigma_MeV':zw['sigma']*1000,'z_weighted_rel':zw['rel_sigma'],
            'z_weighted_shift_percent':100*(zw['sigma']/zr['sigma']-1),
            'z_deconvolved_sigma_MeV':deconv(zw['sigma'])*1000,
            'relative_width_ratio_jpsi_over_z':j['rel_sigma']/zw['rel_sigma'],
            'total_width_ratio_jpsi_over_z':j['sigma']/zw['sigma']})
    out={'method':'Z pT distribution reweighted to the J/psi pT distribution in each |eta| bin; total width from a Gaussian+quadratic fit; natural-width deconvolution with Gamma=2.4952 GeV',
         'caveat':'the Z sigma here is a total Gaussian width, not the free-Voigt Gaussian component in Table III; the two are not interchangeable',
         'rows':rows,
         'summary':{'max_abs_shift_percent':max(abs(r['z_weighted_shift_percent']) for r in rows),
                    'relative_width_ratio_range':[min(r['relative_width_ratio_jpsi_over_z'] for r in rows),max(r['relative_width_ratio_jpsi_over_z'] for r in rows)],
                    'total_width_ratio_range':[min(r['total_width_ratio_jpsi_over_z'] for r in rows),max(r['total_width_ratio_jpsi_over_z'] for r in rows)]}}
    (OUT_ROOT / 'ml' / 'matched_pt_jpsi_z.json').write_text(json.dumps(out,indent=1,allow_nan=False),encoding='utf-8')
    print(json.dumps(out,indent=1))

if __name__ == "__main__":
    main()
