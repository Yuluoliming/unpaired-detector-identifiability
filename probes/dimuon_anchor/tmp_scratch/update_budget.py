import json
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json')
d=json.loads(p.read_text())
for r in d['rows']:
    if r['source']=='event-level common mode':
        r['size']=('0.64% amplitude bound = 0.0041% of mass variance; response-side injection '
                   'rho=4.1e-5 (0.64% amplitude) gives closure 2/36 vs 21/36 at rho=0, '
                   'rho=4.1e-3 (6.4%) gives 0/36; the bound is at the resolution scale, '
                   'not negligible; the old "0.41% variance" would be 6.4% amplitude, 100x the bound')
        r['evidence']='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_units.json; results/ml/common_mode_closure.json'
    if r['source']=='background model order':
        r['size']=('inclusive sigma J/psi 31.89/31.22/31.26 MeV (2.1%), psi2s 35.00/35.57/35.66 (1.9%), '
                   'ups1s 85.88/85.80/84.67 (1.4%); per-slice J/psi max/min median 1.013 (range 1.001-1.038), '
                   'sparse ups1s 1.144; full closure on linear/cubic anchor tables 19/36 and 21/36 vs 21/36 '
                   'delivered, 2/0 flips, max per-cell ratio change 0.095/0.148; not the source of the 13.9% FWHM')
        r['evidence']='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_background_order.json; results/ml/background_order_closure.json'
p.write_text(json.dumps(d, indent=1))
print('updated', len(d['rows']), 'rows')
