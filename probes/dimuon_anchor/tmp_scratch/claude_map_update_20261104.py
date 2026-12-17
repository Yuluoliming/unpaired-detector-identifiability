"""Update docs/paper_numbers/number_map.yaml after Claude's 2026-11-04 follow-up edits to paper/main.tex.

Drops occurrences whose anchors no longer exist, retires quantities that lost all
occurrences, and registers the numbers in the rewritten sentences (FWHM paragraph,
truth-map paragraph, Z position sentence, reproducibility sentence).
Run from the repository root:  py -3.10 tmp/claude_map_update_20261104.py
"""
import re
import yaml

P = 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
m = yaml.safe_load(open(P, encoding='utf-8'))
Q = m['quantities']
O = m['occurrences']
tex = open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex', encoding='utf-8').read()
body = tex.split(r'\begin{document}', 1)[1]
flat = re.sub(r'\s+', ' ', body)

keep = [o for o in O if flat.count(re.sub(r'\s+', ' ', o['anchor'])) == 1]
dropped = [o for o in O if o not in keep]


def J(file, path, expr=None, cat='result', desc=''):
    d = {'category': cat, 'description': desc, 'source': {'kind': 'json', 'file': file, 'path': path}}
    if expr:
        d['expr'] = expr
    return d


W = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/'
new_q = {
    'sideband_cut_mev': {'category': 'input',
                         'description': 'sideband boundary |m-M0| of the global background subtraction, MeV',
                         'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fwhm_systematics.py',
                                    'pattern': r'sidebands outside \+-(60) MeV', 'group': 1, 'unique': True}},
    'anchor_sigma_max_train12': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json', ['cells'],
                                  "max([c['sigma_meas_MeV'] for c in v if c['ipt'] in (1, 2, 3) and c['usable']])",
                                  desc='largest anchor width among the 12 training cells, MeV'),
    'bg_frac_global_pct': J(W + 'w0_background_fraction.json', ['estimator_B', 'orders', 'order_2', 'b'], '100*v',
                            desc='background under the peak over signal peak height, global sideband polynomial (order 2), percent'),
    'bg_frac_percell_pct': J(W + 'w0_background_fraction.json', ['estimator_A', 'b'], '100*v',
                             desc='background under the peak over signal peak height, per-cell quadratic backgrounds, percent'),
    'w5_n_toys': J(W + 'w5_injection.json', ['n_toys'], desc='toys in the known-signal injection'),
    'w5_B_bias_gauss_pct': J(W + 'w5_injection.json', ['bias', 'B2', 'bias_pct'], 'abs(v)',
                             desc='|bias| of the global order-2 subtraction, Gaussian-mixture truth, percent'),
    'w5_B_bias_shape_pct': J(W + 'w5_injection_w3.json', ['bias', 'B2', 'bias_pct'], 'abs(v)',
                             desc='|bias| of the global order-2 subtraction, empirical (W3) signal-shape truth, percent'),
    'w5_A_bias_gauss_pct': J(W + 'w5_injection.json', ['bias', 'A', 'bias_pct'], 'abs(v)',
                             desc='|bias| of the per-cell estimator, Gaussian-mixture truth, percent'),
    'w5_A_bias_shape_pct': J(W + 'w5_injection_w3.json', ['bias', 'A', 'bias_pct'], 'abs(v)',
                             desc='|bias| of the per-cell estimator, empirical signal-shape truth, percent'),
    'w5_A_bias_max_pct': {'category': 'derived',
                          'description': 'largest |bias| of the per-cell estimator over the two injections, percent',
                          'expr': "max(q['w5_A_bias_gauss_pct'], q['w5_A_bias_shape_pct'])"},
    'w4_ss_fwhm_min': J(W + 'w4_samesign_template.json', ['windows', 'win150_sb40', 'ss_sub_fwhm_MeV'],
                        desc='same-sign-template background-subtracted FWHM, +-150 MeV window, sideband from 40 MeV, MeV'),
    'w4_ss_fwhm_max': J(W + 'w4_samesign_template.json', ['windows', 'win250_sb100', 'ss_sub_fwhm_MeV'],
                        desc='same-sign-template background-subtracted FWHM, +-250 MeV window, sideband from 100 MeV, MeV'),
    'fwhm_signal_residual12': J(W + 'w3_cellwise_estimatorA.json', ['sum_residual_fwhm_MeV'],
                                desc='FWHM of the summed per-cell background-subtracted histograms, 12 training cells, MeV'),
    'fwhm_mixture_scaled': {'category': 'derived',
                            'description': 'density mixture FWHM times the median per-cell histogram-to-Gaussian factor, MeV',
                            'expr': "q['per_cell_fwhm_over_sigma']*q['fwhm_density_mixture']"},
    'fwhm_model_over_residual_pct': {'category': 'derived',
                                     'description': 'model FWHM over the per-cell residual-histogram FWHM, minus one, percent',
                                     'expr': "100*(q['fwhm_model']/q['fwhm_signal_residual12']-1)"},
    'fwhm_model_over_scaled_pct': {'category': 'derived',
                                   'description': 'model FWHM over the scaled density mixture, minus one, percent',
                                   'expr': "100*(q['fwhm_model']/q['fwhm_mixture_scaled']-1)"},
    'fwhm_raw_single': J(W + 'w0_background_fraction.json', ['estimator_B', 'raw_fwhm_MeV'],
                         desc='raw data FWHM on the single-shard sample, 1 MeV bins, MeV'),
    'n_events_single_shard': J(W + 'w0_background_fraction.json', ['estimator_B', 'n_data'], cat='dataset',
                               desc='events in the single-shard FWHM sample'),
    'fwhm_raw_full': J(W + 'w1_global_model_fits.json', ['raw_hist_fwhm', 'full_0p5MeV'],
                       desc='raw data FWHM on the full sample, 0.5 MeV bins, MeV'),
    'noz_position_min': {'category': 'derived',
                         'description': 'lowest no-Z pass count in the seed-paired position comparison',
                         'expr': "min(q['noz_position_pass_0'], q['noz_position_pass_1'], q['noz_position_pass_2'])"},
    'noz_position_max': {'category': 'derived',
                         'description': 'highest no-Z pass count in the seed-paired position comparison',
                         'expr': "max(q['noz_position_pass_0'], q['noz_position_pass_1'], q['noz_position_pass_2'])"},
    'pair_pt_change_rms_pct': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json', ['e_pair_pt_relative_change', 'percent_rms'],
                                desc='rms relative change of pair pT under the truth construction, percent'),
    'rebuilt_phi_rms': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json', ['a_rebuilt_minus_generator', 'muon_phi', 'rms'],
                         desc='per-muon lab phi rms, rebuilt truth minus generator truth, injection with sigma_phi=1e-4, rad'),
    'rebuilt_eta_rms': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json', ['a_rebuilt_minus_generator', 'muon_eta', 'rms'],
                         desc='per-muon lab eta rms, rebuilt truth minus generator truth, injection with sigma_eta=3e-4, rad'),
    'injected_sigma_phi': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json', ['config', 'sigma_phi_injected'], cat='input',
                            desc='sigma_phi injected in the truth-map check'),
    'rerun_extra_fields': J('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_reproducibility.json', ['n_only_rerun'],
                            desc='numeric fields present only in the closure rerun'),
    'validation_tests_count': {'category': 'structural',
                               'reason': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_simulator.py defines exactly two truth-free tests (Test A, Test B)'},
}
for k, v in new_q.items():
    assert k not in Q, k
    Q[k] = v


def occ(q, anchor, text, nth=1, rnd='auto', sec='', reason=None):
    a = re.sub(r'\s+', ' ', anchor)
    assert flat.count(a) == 1, (flat.count(a), anchor)
    assert a.count(text) >= nth, (text, anchor)
    d = {'quantity': q, 'anchor': a, 'text': text, 'nth': nth, 'round': rnd, 'section': sec}
    if reason:
        d['reason'] = reason
    return d


S1, S2, S3 = 'Closure and its limits', 'Where the calibration stops', 'Methods'
A_sub = r'gives a background-subtracted data FWHM of $60.8$--$64.2$~MeV, but those'
A_bg = r'places the background under the peak at $25\%$ of the peak height, against $8\%$ from the per-cell fits'
A_bias = r'the global subtraction is low by $4.9$--$7.5\%$, while the per-cell estimator is within $0.8\%$'
A_ss = r'raises the global result from $62.5$ towards $67.8$~MeV'
A_res = r'summed signal histogram of the 12 training cells has a FWHM of $67.7$~MeV'
A_mix = (r'yield-weighted mixture of the 12 anchor Gaussians has $70.0$~MeV, or $67.5$~MeV after the median '
         r'per-cell histogram-to-Gaussian factor $0.965$')
A_mod = r"model's $68.6$~MeV is $1.3$--$1.6\%$ above these"
A_raw = r'$69.9$~MeV for the data on the same 260{,}068-event sample and $72.0$~MeV on the full sample'
A_band = r'shows no width discrepancy beyond the $1$--$2\%$ level'
A_z = r'which retains FSR, the same three bins close 22--24/36 in three seeds against 18--21/36 without them'
A_gain = r'The gains are three, five and one slices, inside the seed spread'
A_ang = r'by $9.9\times10^{-5}$~rad rms in $\phi$ and $3.0\times10^{-4}$ in $\eta$ per muon'
A_ang2 = r'lab $\phi$ differs from the generator truth by $9.9\times10^{-5}$~rad rms per muon'
A_ang3 = r'($9.9\times10^{-5}$~rad rms in $\phi$ against a generator truth smeared with $\sigma_\phi=10^{-4}$)'
E5, E4 = r'9.9\times10^{-5}', r'3.0\times10^{-4}'
new = [
    occ('sideband_cut_mev', r'A global polynomial fitted to the $|m-m_{J/\psi}|>60$~MeV sidebands', '60', sec=S1),
    occ('fwhm_data_order3', A_sub, '60.8', sec=S1),
    occ('fwhm_data_order1', A_sub, '64.2', sec=S1),
    occ('anchor_sigma_max_train12', r'of the forward cells, whose widths reach $57.6$~MeV', '57.6', sec=S1),
    occ('bg_frac_global_pct', A_bg, '25', sec=S1),
    occ('bg_frac_percell_pct', A_bg, '8', sec=S1),
    occ('w5_n_toys', r'In a 50-toy injection with a known signal shape', '50', sec=S1),
    occ('w5_B_bias_gauss_pct', A_bias, '4.9', sec=S1),
    occ('w5_B_bias_shape_pct', A_bias, '7.5', sec=S1),
    occ('w5_A_bias_max_pct', A_bias, '0.8', rnd='le', sec=S1, reason='"within 0.8%" is an upper bound on the per-cell bias'),
    occ('w4_ss_fwhm_min', A_ss, '62.5', sec=S1),
    occ('w4_ss_fwhm_max', A_ss, '67.8', sec=S1),
    occ('n_train_anchors', A_res, '12', sec=S1),
    occ('fwhm_signal_residual12', A_res, '67.7', sec=S1),
    occ('n_train_anchors', A_mix, '12', sec=S1),
    occ('fwhm_density_mixture', A_mix, '70.0', sec=S1),
    occ('fwhm_mixture_scaled', A_mix, '67.5', sec=S1),
    occ('per_cell_fwhm_over_sigma', A_mix, '0.965', sec=S1),
    occ('fwhm_peakheight', r'(the unnormalised peak-height convention would give $75.4$~MeV)', '75.4', sec=S1),
    occ('fwhm_model', A_mod, '68.6', sec=S1),
    occ('fwhm_model_over_residual_pct', A_mod, '1.3', sec=S1),
    occ('fwhm_model_over_scaled_pct', A_mod, '1.6', sec=S1),
    occ('fwhm_raw_single', A_raw, '69.9', sec=S1),
    occ('n_events_single_shard', A_raw, '260{,}068', rnd='exact', sec=S1),
    occ('fwhm_raw_full', A_raw, '72.0', sec=S1),
    occ('fwhm_model_over_residual_pct', A_band, '1', rnd='ge', sec=S1,
        reason='lower end of the stated 1-2% band; the smaller model excess is at least 1%'),
    occ('fwhm_model_over_scaled_pct', A_band, '2', rnd='le', sec=S1,
        reason='upper end of the stated 1-2% band; the larger model excess is at most 2%'),
    occ('three_position_bins', A_z, 'three', nth=1, sec=S2),
    occ('z_prior_pass_min', A_z, '22', sec=S2),
    occ('z_prior_pass_max', A_z, '24', sec=S2),
    occ('closure_total', A_z, '36', nth=1, sec=S2),
    occ('noz_position_min', A_z, '18', sec=S2),
    occ('noz_position_max', A_z, '21', sec=S2),
    occ('closure_total', A_z, '36', nth=2, sec=S2),
    occ('z_position_gain_0', A_gain, 'three', sec=S2),
    occ('z_position_gain_1', A_gain, 'five', sec=S2),
    occ('z_position_gain_2', A_gain, 'one', sec=S2),
    occ('pair_pt_change_rms_pct', r'which changes by an rms of $0.3\%$ in a toy check', '0.3', sec=S2),
    occ('rebuilt_phi_rms', A_ang, E5, rnd='sig2', sec=S2),
    occ('rebuilt_eta_rms', A_ang, E4, rnd='sig2', sec=S2),
    occ('rebuilt_phi_rms', A_ang2, E5, rnd='sig2', sec=S2),
    occ('rebuilt_phi_rms', A_ang3, E5, rnd='sig2', sec=S3),
    occ('injected_sigma_phi', A_ang3, '10^{-4}', rnd='sig1', sec=S3),
    occ('rerun_extra_fields', r'the rerun adds one zero-valued field and a new timestamp', 'one', sec=S3),
    occ('validation_tests_count', r'runs two truth-free closure tests of the fast simulator', 'two', sec=S3),
]
m['occurrences'] = keep + new
used = set(o['quantity'] for o in m['occurrences'])
retired = []
for k, q in Q.items():
    if k not in used and any(o['quantity'] == k for o in dropped) and not q.get('retired'):
        q['retired'] = True
        q['retired_reason'] = ('sentence removed or rewritten in paper/main.tex on 2026-11-04 '
                               '(Claude follow-up edits; see docs/RESPONSE_NOTES_ROUND3_2026-11-04.md)')
        retired.append(k)
yaml.safe_dump(m, open(P, 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False, width=4000)
print('dropped', len(dropped), 'added', len(new), 'retired', retired)
