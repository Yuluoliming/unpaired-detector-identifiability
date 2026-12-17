import json
d = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json'))
print('summary(model vs truth):', json.dumps(d['d4']['compare_cells']['summary'], indent=1))
print('zero a_to_b summary:', json.dumps(d['zero_reference']['halves']['a_to_b']['summary'], indent=1))
print('zero bootstrap per_metric:', json.dumps(d['zero_reference']['bootstrap']['per_metric'], indent=1))
print('notes:', json.dumps(d['notes'], indent=1)[:1200])
