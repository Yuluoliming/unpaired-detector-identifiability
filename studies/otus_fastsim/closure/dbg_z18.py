import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_z_drop18.json',encoding='utf-8'))
print(list(d.keys()))
cs=d['cases']; k=list(cs)[0]; c=cs[k]
print('case',k,'drop',c.get('drop_cells'),'used',c.get('cells_used'))
m=c.get('merged',c)
print('merged',json.dumps({kk:m.get(kk) for kk in ['rel_mu_pct','rel_sigma_pct','mu_O','mu_E','sigma_O','sigma_E','chi2_ndf_O','chi2_ndf_E','flag']},ensure_ascii=False)[:900])
b=c.get('bootstrap')
if b: print('boot merged', json.dumps(b.get('merged'))[:600])