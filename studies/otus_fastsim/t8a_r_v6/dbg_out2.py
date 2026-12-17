import json,sys,os
sys.stdout.reconfigure(encoding='utf-8')
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json'
o=json.load(open(p,encoding='utf-8'))
print('size',os.path.getsize(p),'status',o['status'],'wall',o['wall_s'])
d=o['q1_field_provenance']['dmm_mc_defect']['stored_summary_vs_recomputed']
print('consistent',d['consistent'])
print('stored',d['stored'])
print('recomp',{k:d['recomputed_from_stored_column'][k] for k in ('max_abs_diff','pull_rms','pull_mean','n_abs_diff_gt_1e_3')})
print('q1 identity',o['q1_field_provenance']['shape_a_b_vs_amplitude_by_eta']['all_ok'])
print('q1 item ok',o['q1_field_provenance']['item_by_item']['all_items_reproduced'])
print('report ok',o['q1_field_provenance']['report_table_check']['all_ok'])
print('fig1 ok',o['q2_ratios']['fig1_reproduction']['all_reproduced'])
print('ratios', {r['role']+str(r['eta_idx']):round(r['ratio_mc_over_data'],6) for r in o['q2_ratios']['rows']})
print('d19',o['d19']['verdict'])
print('files',len(o['files']), 'all sha', all(f['sha256'] for f in o['files']))
print('keys',list(o.keys()))
