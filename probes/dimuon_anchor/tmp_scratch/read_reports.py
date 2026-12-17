
import json, glob
for f in sorted(glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_*.json'))[-4:]:
    d=json.load(open(f))
    print(f, {k:d[k] for k in d if k in ('regions','shape_bins_available','position_bins_available','bins_used','final_loss')})
    ab=d.get('anchor_bins')
    if ab: print('   anchor_bins:', json.dumps(ab)[:500])
