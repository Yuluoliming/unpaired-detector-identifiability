import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
 if o['quantity'] in ('z_reweight_bound_pct','numeric_agreement_tolerance_pct','agreement_tolerance_pct','bootstrap_interval_low','bootstrap_interval_high','bootstrap_range_low','bootstrap_range_high','flat_best4_over_floor','flat_median4_over_floor'):
  print(o['quantity'],'|',o.get('text'),'|',o.get('mode'),'|',repr(o.get('anchor','')[:90]))
