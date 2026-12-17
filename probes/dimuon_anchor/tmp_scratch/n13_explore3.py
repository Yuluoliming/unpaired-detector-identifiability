
import json
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
for q in ['b_marginal_analytic','s_phi_marginal','cond_weighted','z_gamma_over_sigma_fixed']:
 for r in cr['results']:
  if r['quantity']==q:
   print(q,r['line'],repr(r['text']),'round',r['round'],'status',r['status'],'computed',r['computed'],'rounded',r['rounded_computed'])
