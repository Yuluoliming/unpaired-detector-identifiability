
import json,glob,os
for f in glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_*.json'):
    d=json.load(open(f))
    if 'shape_bins_available' in d:
        print(os.path.basename(f), d.get('regions'), 'shape', d['shape_bins_available'], 'bins_used', d['bins_used'])
