import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W5_z_fsr.json',encoding='utf-8'))
print('== qed_off ==')
q=d['qed_off']
for k in ('n_events','n_stored','mean_1mx','mean_1mx_on','rel_diff_pct','frac_both_unchanged','frac_both_unchanged_on','post_median_GeV','post_sigma68_GeV','post_median_on_GeV','post_sigma68_on_GeV','mean_ng','mean_ng_on','criterion','triggered','double_radiation_suspect'):
    print(' ',k,'=',q.get(k))
print(' mechanism:', json.dumps(q.get('mechanism'),ensure_ascii=False)[:600])
print()
print('== s_scan ==')
s=d['s_scan']
for k in ('primary_cell_set','n_points','s_star_width','s_star_mu','s_star_width_extrapolated','s_star_mu_extrapolated'):
    print(' ',k,'=',s.get(k))
print(' rows:')
for row in s.get('rows') or []:
    print('   ', {k:row.get(k) for k in ('s','rel_mu_pct','rel_sigma_pct','converged')})
print(' note:', s.get('s_star_note'))
print()
print('== generators ==')
for k,v in d['generators'].items():
    print(' ',k, json.dumps(v,ensure_ascii=False)[:400])
print()
print('== wall ==', json.dumps(d.get('wall_breakdown'),ensure_ascii=False))
print('== closure_check ==', json.dumps({k:v for k,v in d['closure_check'].items() if not isinstance(v,dict)},ensure_ascii=False))