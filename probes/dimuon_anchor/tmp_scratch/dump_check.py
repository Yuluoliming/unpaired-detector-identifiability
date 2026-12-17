import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
print(type(r), list(r)[:10])
def walk(x):
 if isinstance(x,list):
  for it in x: yield from walk(it)
 elif isinstance(x,dict):
  if x.get('quantity') in ('flat_best4_over_floor','flat_median4_over_floor','bootstrap_median','bootstrap_interval_low','bootstrap_interval_high','bootstrap_range_low','bootstrap_range_high','z_reweight_bound_pct','numeric_agreement_tolerance_pct','agreement_tolerance_pct','z_position_gain_0','z_position_gain_1','z_position_gain_2','z_position_gain_low','z_position_gain_high','bootstrap_median'):
   print(x.get('quantity'),x.get('computed'),x.get('text'),x.get('status'))
  for v in x.values(): yield from walk(v)
list(walk(r))
