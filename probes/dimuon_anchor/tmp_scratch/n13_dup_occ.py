
import json,yaml
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
occ={}
for o in mp['occurrences']: occ.setdefault(o['quantity'],[]).append(o)
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
ctx={}
for r in cr['results']:
    ctx.setdefault(r['quantity'],[]).append((r['line'],r['text'],r['section']))
for q in ['train12_slope','train_hist_slope','theta0_a0_pct','truth_constant_term_pct','closure_median_pct','unc_median_pct','closure_seed_pct','unc_median_seed_pct','z_voigt_min','z_table_voigt_0','z_voigt_max','z_table_voigt_2','psi2s_med_hist','out_med_hist']:
    print('###',q,ctx.get(q))
    for o in occ.get(q,[])[:5]: print('  ',o['line'],repr(o['text']),o['anchor'][:120])
