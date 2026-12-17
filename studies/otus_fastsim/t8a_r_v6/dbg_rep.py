import json,sys
sys.stdout.reconfigure(encoding='utf-8')
o=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json',encoding='utf-8'))
rows=o['q1_field_provenance']['report_table_check']['rows']
for r in rows:
    bad=[]
    if r['rel_diff_A']>=2e-3: bad.append('A %.3g'%r['rel_diff_A'])
    if r['abs_diff_phase']>=2e-3: bad.append('ph %.3g'%r['abs_diff_phase'])
    if r['rel_diff_chi2_ndf']>=5e-3: bad.append('chi %.3g'%r['rel_diff_chi2_ndf'])
    if r['rel_diff_A_alt_model'] is not None and r['rel_diff_A_alt_model']>=2e-3: bad.append('alt %.3g'%r['rel_diff_A_alt_model'])
    if bad: print(r['group'],r['role'],r['eta_idx'],r['label'],r['report'],r['json'],bad)
