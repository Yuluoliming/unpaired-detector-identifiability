import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r\V7_closure_z_drop18.json',encoding='utf-8'))
print(json.dumps({k:(v if not isinstance(v,dict) else list(v.keys())) for k,v in d.items()},ensure_ascii=False)[:600])
c=d.get('cases') or {}
for k,v in c.items():
    print('CASE',k)
    print(' drop',v.get('drop_cells'),'used',v.get('cells_used'))
    m=v.get('merged') or {}
    print(' merged',{kk:m.get(kk) for kk in ('mu_O','mu_E','sigma_O','sigma_E','rel_mu_pct','rel_sigma_pct','chi2_ndf_O','chi2_ndf_E')})
    print(' flag',v.get('flag'))