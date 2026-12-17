import json, hashlib, os
P=r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json'
raw=open(P,'rb').read(); print('V1 sha256', hashlib.sha256(raw).hexdigest().upper(), 'bytes', len(raw))
J=json.loads(raw.decode('utf-8'))
print('status', J['status'], '| cells', J['bootstrap']['n_cells_completed'], '/', J['bootstrap']['n_cells_requested'], '| missing', J['bootstrap']['n_cells_missing'], '| fallbacks100', J['bootstrap']['n_100rep_fallbacks'], '| failures', len(J['bootstrap']['failures']), '| wall_s', J['bootstrap']['wall_s'])
h=J['headline']['requested_three_conventions']
for sc in ('all_states','jpsi_psi2s','jpsi_psi2s_ipt0'):
    for v in ('original','filter_only','both'):
        d=h[v][sc]
        print(sc, v, 'n_meas', d['n_measured'], 'ge3', d['n_abs_pull_ge_3'], 'exp_nmeas %.4f' % d['expected_0.27pct_x_n_measured'], 'exp_k5ref %.4f' % d['expected_0.27pct_x_k5_reference'])
print('sens filter_fsr', J['sensitivity']['filter_fsr']['n_measured'], J['sensitivity']['filter_fsr']['n_abs_pull_ge_3'])
print('sens bootstrap_only', J['sensitivity']['bootstrap_only']['n_measured'], J['sensitivity']['bootstrap_only']['n_abs_pull_ge_3'])
print('repro', J['reproduction']['reproduced'], J['reproduction']['rerun_original_n_measured'], J['reproduction']['rerun_original_n_abs_pull_ge_3'], 'maxdiff', J['reproduction']['max_abs_pull_diff'], 'beyond_tol', J['reproduction']['n_mismatches_beyond_tolerance'], 'class_identical', J['reproduction']['classification_identical'])
print('common', J['common_measured_set']['n_entries'], J['common_measured_set']['counts'])
print('supplement', sorted(J['supplement'].keys()))
raw2=open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U1_k5_recheck.json','rb').read()
print('U1 json sha256 (must be 8EBB...E839E1)', hashlib.sha256(raw2).hexdigest().upper())