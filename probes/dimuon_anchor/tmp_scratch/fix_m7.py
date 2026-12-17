# -*- coding: utf-8 -*-
import yaml, json, shutil, re
from pathlib import Path
p = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
shutil.copyfile(p, 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_m7')
d = yaml.safe_load(p.read_text(encoding='utf-8'))
q = d['quantities']
occ = d['occurrences']

def src(file, path):
    return {'kind':'json','file':file,'path':path}

# ---- quantity sources ----
q['paired_pass_diff'].update({
    'description':'paired pass-fraction difference network minus family under the soft estimator, median of the bootstrap distribution',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_pass','bootstrap_median'])})
q['paired_pass_ci_low'].update({
    'description':'lower 95% paired pass-fraction difference, soft estimator, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_pass','ci95',0])})
q['paired_pass_ci_high'].update({
    'description':'upper 95% paired pass-fraction difference, soft estimator, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_pass','ci95',1])})
q['paired_mean_diff'].update({
    'description':'paired mean-log-squared difference network minus family under the soft estimator, bootstrap median',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_mean_log_sq','bootstrap_median'])})
q['paired_mean_ci_low'].update({
    'description':'lower 95% paired mean-log-squared difference, soft estimator, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_mean_log_sq','ci95',0])})
q['paired_mean_ci_high'].update({
    'description':'upper 95% paired mean-log-squared difference, soft estimator, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_mean_log_sq','ci95',1])})
q['paired_fraction_raw'] = {
    'category':'result',
    'description':'fraction of paired bootstrap resamples in which the network has the lower mean squared log ratio, soft estimator',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','delta_mean_log_sq','fraction_network_better'])}
q['paired_fraction_neural_better'] = {
    'category':'derived',
    'description':'fraction of paired bootstrap resamples in which the network has the lower mean squared log ratio, soft estimator, percent',
    'expr':'100.0 * q["paired_fraction_raw"]'}
q['delivered_pass_diff'].update({
    'description':'paired pass-fraction difference family histogram minus network histogram, displayed with the paper sign convention, bootstrap median',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_pass','bootstrap_median'])})
q['delivered_pass_ci_low'].update({
    'description':'lower 95% paired pass-fraction difference, histogram estimators, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_pass','ci95',0])})
q['delivered_pass_ci_high'].update({
    'description':'upper 95% paired pass-fraction difference, histogram estimators, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_pass','ci95',1])})
q['delivered_mean_diff'].update({
    'description':'paired mean-log-squared difference, histogram estimators, bootstrap median',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_mean_log_sq','bootstrap_median'])})
q['delivered_mean_ci_low'].update({
    'description':'lower 95% paired mean-log-squared difference, histogram estimators, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_mean_log_sq','ci95',0])})
q['delivered_mean_ci_high'].update({
    'description':'upper 95% paired mean-log-squared difference, histogram estimators, rebuilt paired bootstrap',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','delivered_hist','delta_mean_log_sq','ci95',1])})
q['family_only'] = {
    'category':'result',
    'description':'number of discordant cells passed by the family but not the network under the soft estimator',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','discordant','family_only'])}
q['network_only'] = {
    'category':'result',
    'description':'number of discordant cells passed by the network but not the family under the soft estimator',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json',['arms','soft_core','discordant','network_only'])}
q['n_recorded_values'].update({
    'description':'numeric leaves in the archived delivered closure that the rerun reproduces',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_reproducibility.json',['n_numeric_leaves_archived'])})
q['n_recorded_values'].pop('reason', None)
q['map_angle_scale_rad'].update({
    'description':'maximum direction change of a muon three-momentum under a common scale, float64, rad',
    'expr':'max(e["max_muon_angle_change_rad"] for e in q["common_scale_entries"])'})
q['map_angle_scale_rad'].pop('source', None); q['map_angle_scale_rad'].pop('reason', None)
q['common_scale_entries'] = {
    'category':'result',
    'description':'per-scale maximum direction changes in the truth-map common-scale check, rad',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json',['d_common_scale'])}
q['lab_angle_rms_rad'].update({
    'description':'rms of the rebuilt-truth minus generator-truth per-muon lab azimuthal angle, rad; pair-level rms is larger',
    'source':src('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json',['a_rebuilt_minus_generator','muon_phi','rms'])})
q['lab_angle_rms_rad'].pop('reason', None)
q['pair_pt_rms_pct']['reason'] = ('R4 measured 0.3009% (results/ml/truth_map_properties.json e_pair_pt_relative_change.percent_rms), '
    'not the 0.8% printed in the paper; no artifact supports 0.8%. R4 forbids a paper edit, so this stays UNSOURCED with a suggestion in REPORT_FOLLOWUP.')

# ---- replace occurrences for affected quantities ----
affected = {
 'paired_pass_diff','paired_pass_ci_low','paired_pass_ci_high','paired_mean_diff',
 'paired_mean_ci_low','paired_mean_ci_high','paired_fraction_neural_better',
 'delivered_pass_diff','delivered_pass_ci_low','delivered_pass_ci_high',
 'delivered_mean_diff','delivered_mean_ci_low','delivered_mean_ci_high',
 'family_only','network_only','n_recorded_values','map_angle_scale_rad',
 'pair_pt_rms_pct','lab_angle_rms_rad'}
before = len(occ)
occ = [o for o in occ if o.get('quantity') not in affected]
removed = before - len(occ)

def add(qid, text, anchor, section, nth=1, rnd='auto', **kw):
    o = {'quantity':qid,'anchor':anchor,'text':text,'nth':nth,'round':rnd,'section':section}
    o.update(kw)
    occ.append(o)

add('paired_pass_diff', '-0.05', r'held-out cells gives a pass-fraction difference of $-0.05$ with $95\%$ interval', 'Benchmark')
add('paired_pass_ci_low', '-0.35', r'difference of $-0.05$ with $95\%$ interval $[-0.35,+0.25]$', 'Benchmark')
add('paired_pass_ci_high', '+0.25', r'difference of $-0.05$ with $95\%$ interval $[-0.35,+0.25]$', 'Benchmark')
add('paired_mean_diff', '-0.00038', r'and a mean-$\log^2$ difference of $-0.00038$ with interval', 'Benchmark')
add('paired_mean_ci_low', '-0.0088', r'difference of $-0.00038$ with interval $[-0.0088,+0.0067]$', 'Benchmark')
add('paired_mean_ci_high', '+0.0067', r'difference of $-0.00038$ with interval $[-0.0088,+0.0067]$', 'Benchmark')
add('paired_fraction_neural_better', '53.5', r'$[-0.0088,+0.0067]$; the network is better in $53.5\%$ of resamples', 'Benchmark')
add('family_only', '5', r'discordant pass counts (5 family-only, 4 network-only)', 'Benchmark')
add('delivered_pass_diff', '-0.20', r'The paired pass difference is $-0.20$ with interval', 'Benchmark')
add('delivered_pass_ci_low', '-0.50', r'with interval $[-0.50,+0.10]$, not significant', 'Benchmark')
add('delivered_pass_ci_high', '+0.10', r'with interval $[-0.50,+0.10]$, not significant', 'Benchmark')
add('delivered_mean_diff', '+0.106', r'continuous loss favours the family by $+0.106$', 'Benchmark')
add('delivered_mean_ci_low', '+0.010', r'favours the family by $+0.106$ $[+0.010,+0.290]$', 'Benchmark')
add('delivered_mean_ci_high', '+0.290', r'favours the family by $+0.106$ $[+0.010,+0.290]$', 'Benchmark')
add('n_recorded_values', '526', r'Rerunning the closure on the delivered checkpoint reproduces all 526', 'Methods')
add('map_angle_scale_rad', r'3\times10^{-10}', r'preserves the direction of each momentum under a common scale to $3\times10^{-10}$~rad', 'Where the calibration stops', rnd='le', reason='float64 measurement 3.9e-16 rad is far below the quoted bound')
add('map_angle_scale_rad', r'3\times10^{-10}', r'The $3\times10^{-10}$ figure is a property of the map', 'Where the calibration stops', rnd='le', reason='float64 measurement 3.9e-16 rad is far below the quoted bound')
add('pair_pt_rms_pct', '0.8', r'which changes by an rms of $0.8\%$ in a toy check', 'Where the calibration stops')
add('lab_angle_rms_rad', r'1.0\times10^{-4}', r"pair's lab angles differ from the generator truth by $1.0\times10^{-4}$~rad rms, which is of order $\sigma_\phi$", 'Where the calibration stops', rnd='tol_rel', tol_rel=0.02, reason='per-muon phi rms 9.94e-5 rad; 0.6% from 1.0e-4')
add('lab_angle_rms_rad', r'1.0\times10^{-4}', r"pair's lab angles differ from the generator truth by $1.0\times10^{-4}$~rad rms, the same size as the injected $\sigma_\phi$", 'Where the calibration stops', rnd='tol_rel', tol_rel=0.02, reason='per-muon phi rms 9.94e-5 rad; 0.6% from 1.0e-4')
add('lab_angle_rms_rad', r'10^{-4}', r'reconstructed lab angles differ from the generator truth by $10^{-4}$~rad rms', 'Methods', rnd='auto')

d['occurrences'] = occ
p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=1000), encoding='utf-8')
print('removed', removed, 'now', len(occ), 'quantities', len(q))
