"""Register the numbers introduced by the round-4 writing edit (Claude, 2026-11-05).

Adds new quantities (with sources) and occurrences for every UNMAPPED token left after
tmp/claude_reanchor_20261105.py. Each occurrence anchor is a literal locator that must be
unique in the whitespace-collapsed paper. Aborts without writing on any failure.
"""
import re
import sys
from pathlib import Path

import yaml

MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
spec = yaml.safe_load(MAP.read_text(encoding='utf-8'))
Q = spec['quantities']
occs = spec['occurrences']
paper = re.sub(r'\s+', ' ', Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')).strip()

MA = 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py'
VP = 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_perbin.py'
NEW_Q = {
    'n_pairs_million': {'category': 'derived', 'description': 'opposite-sign dimuon pairs in the dataset, millions',
                        'expr': "q['n_pairs']/1e6"},
    'unit_word_million': {'category': 'structural', 'description': 'unit word attached to n_pairs_million; not a separate number'},
    'cms_data_year': {'category': 'dataset', 'description': 'data-taking year of the CMS open-data sample (DoubleMuParked 2012, cmsopendata reference)',
                      'source': {'kind': 'constant', 'value': 2012}},
    'n_highpt_usable_cells': {'category': 'derived', 'description': 'usable J/psi anchor cells in the 40-200 GeV bin; the only unusable grid cell is a high-pT cell',
                              'expr': "q['n_highpt_cells'] - (q['n_cells_total'] - q['n_cells_usable'])"},
    'two_expansion_points': {'category': 'structural', 'description': 'reference and fitted expansion points of the Fisher analysis; expository count'},
    'two_resonances_calib': {'category': 'structural', 'description': 'J/psi and Z used by the ATLAS calibration; expository count'},
    'formula_one': {'category': 'structural', 'description': 'the 1 in a0(1+s eta^2); formula structure'},
    'one_cell_definition': {'category': 'structural', 'description': 'one bin / one cell in the cell and slice definitions; definitional'},
    'three_width_estimators': {'category': 'structural', 'description': 'anchor fit, histogram fit and soft-core width; protocol count'},
    'two_prior_uses': {'category': 'structural', 'description': 'the generator prior is used for the second truth ensemble and the Z peak; expository count'},
    'roch_fit_a0_pct': {'category': 'result', 'description': 'fitted point a0 of the five-parameter family on the 12 training anchors, percent',
                        'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json', 'path': ['params', 'a0']}, 'expr': 'v*100'},
    'roch_fit_b': {'category': 'result', 'description': 'fitted point b of the five-parameter family, per GeV',
                   'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json', 'path': ['params', 'b_per_GeV']}},
    'roch_fit_s_eta': {'category': 'result', 'description': 'fitted point sigma_eta of the five-parameter family',
                       'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json', 'path': ['params', 'sigma_eta']}},
    'roch_fit_eta_slope': {'category': 'result', 'description': 'fitted |eta| slope s in a0(1+s eta^2)',
                           'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json', 'path': ['params', 'eta_slope']}},
    'fitted_point_s_phi_held': {'category': 'input', 'description': 'sigma_phi held fixed at the fitted expansion point',
                                'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json', 'path': ['meta', 'theta_fitted', 3]}},
    'b_marginal_train12_theta0': {'category': 'result', 'description': 'b marginal uncertainty, 12 training cells, theta0, percent',
                                  'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json', 'path': ['table_3x2', 1, 'theta0', 1]}},
    'b_marginal_train12_fitted': {'category': 'result', 'description': 'b marginal uncertainty, 12 training cells, fitted point, percent',
                                  'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json', 'path': ['table_3x2', 1, 'fitted', 1]}},
    'n_indomain_lowpt': {'category': 'derived', 'description': 'J/psi closure cells with pT<40 GeV that are not training cells',
                         'expr': "q['closure_jpsi_n'] - q['n_train_anchors']"},
    'n_indomain_extra_cells': {'category': 'derived', 'description': 'in-domain benchmark cells beyond the training cells',
                               'expr': "q['lookup_in_sample_n'] - q['n_train_anchors']"},
    'jpsi_matched_sigma_0': {'category': 'result', 'description': 'J/psi width at matched pT, eta bin 0, MeV',
                             'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json', 'path': ['rows', 0, 'jpsi_sigma_MeV']}},
    'jpsi_matched_sigma_1': {'category': 'result', 'description': 'J/psi width at matched pT, eta bin 1, MeV',
                             'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json', 'path': ['rows', 1, 'jpsi_sigma_MeV']}},
    'jpsi_matched_sigma_2': {'category': 'result', 'description': 'J/psi width at matched pT, eta bin 2, MeV',
                             'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json', 'path': ['rows', 2, 'jpsi_sigma_MeV']}},
    'rebuild_pt_change_rms_pct': {'category': 'result', 'description': 'rms relative pair-pT change of the mass rebuild over the +-150 MeV J/psi window, percent',
                                  'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rebuild_preserved_quantities.json', 'path': ['pt_relative_change', 'percent_rms']}},
    'ref_eta_ratio_pred_min': {'category': 'result', 'description': 'reference-response forward-to-central width ratio, smallest over eta rows',
                               'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json', 'path': ['trend', 'toy_paper', 'eta_ratio']},
                               'expr': "min(x['pred'] for x in v.values())"},
    'ref_eta_ratio_pred_max': {'category': 'result', 'description': 'reference-response forward-to-central width ratio, largest over eta rows',
                               'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json', 'path': ['trend', 'toy_paper', 'eta_ratio']},
                               'expr': "max(x['pred'] for x in v.values())"},
    'ref_eta_ratio_meas_min': {'category': 'result', 'description': 'measured forward-to-central width ratio, smallest over eta rows',
                               'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json', 'path': ['trend', 'toy_paper', 'eta_ratio']},
                               'expr': "min(x['meas'] for x in v.values())"},
    'ref_eta_ratio_meas_max': {'category': 'result', 'description': 'measured forward-to-central width ratio, largest over eta rows',
                               'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json', 'path': ['trend', 'toy_paper', 'eta_ratio']},
                               'expr': "max(x['meas'] for x in v.values())"},
    'ref_n_within_10pct': {'category': 'result', 'description': 'usable cells where the reference response is within 10% of the measured width',
                           'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json', 'path': ['comparison', 'toy_paper', 'n_pass_10pct']}},
    'n_eta_bins': {'category': 'input', 'description': 'number of mean-|eta| bins in the anchor grid',
                   'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json', 'path': ['eta_edges']}, 'expr': 'len(v)-1'},
    'n_pt_bins': {'category': 'input', 'description': 'number of mean-pT bins in the anchor grid',
                  'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json', 'path': ['pt_edges']}, 'expr': 'len(v)-1'},
    'tail3_frac_min_pct': {'category': 'result', 'description': 'smallest background-subtracted yield beyond 3 sigma over the usable J/psi cells, percent of peak yield',
                           'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json', 'path': ['regions', 'jpsi', 'slices']},
                           'expr': "min(s['fit']['tail_frac_3sig'] for s in v if s['usable'])*100"},
    'tail3_frac_max_pct': {'category': 'result', 'description': 'largest background-subtracted yield beyond 3 sigma over the usable J/psi cells, percent of peak yield',
                           'source': {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json', 'path': ['regions', 'jpsi', 'slices']},
                           'expr': "max(s['fit']['tail_frac_3sig'] for s in v if s['usable'])*100"},
    'n_fit_starts': {'category': 'input', 'description': 'initial widths tried by the histogram fit',
                     'source': {'kind': 'text', 'file': VP, 'pattern': r'n_starts: int = (\d+)', 'group': 1, 'unique': True}},
    'fit_start_min_pct': {'category': 'input', 'description': 'smallest initial width of the histogram fit, percent of the mass',
                          'source': {'kind': 'text', 'file': VP, 'pattern': r'np\.linspace\((0\.004) \* m0, (0\.06) \* m0', 'group': 1, 'unique': True}, 'expr': 'v*100'},
    'fit_start_max_pct': {'category': 'input', 'description': 'largest initial width of the histogram fit, percent of the mass',
                          'source': {'kind': 'text', 'file': VP, 'pattern': r'np\.linspace\((0\.004) \* m0, (0\.06) \* m0', 'group': 2, 'unique': True}, 'expr': 'v*100'},
    'fit_sigma_bound': {'category': 'input', 'description': 'upper bound on the histogram-fit sigma, fraction of the mass',
                        'source': {'kind': 'text', 'file': VP, 'pattern': r'\[np\.inf, hi, (0\.15) \* m0', 'group': 1, 'unique': True}},
    'fit_min_entries': {'category': 'input', 'description': 'minimum entries for a histogram fit',
                        'source': {'kind': 'text', 'file': VP, 'pattern': r'if y\.sum\(\) < (\d+):', 'group': 1, 'unique': True}},
    'soft_h_jpsi_mev': {'category': 'derived', 'description': 'soft-core weight width h at the J/psi, MeV',
                        'expr': "q['soft_window_frac']*q['jpsi_pdg_mass']*1000"},
    'pythia_version': {'category': 'input', 'description': 'Pythia version used for the generator prior',
                       'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md', 'pattern': r'\*\*Pythia\*\* \| \*\*(8\.318)\*\*', 'group': 1, 'unique': True},
                       'round': 'exact'},
    'zprior_window_lo': {'category': 'input', 'description': 'lower edge of the Z prior mass window, GeV',
                         'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/mc/build_zprior_npz.py', 'pattern': r'"z": \((\d+)\.0, (\d+)\.0\)', 'group': 1, 'unique': True}},
    'zprior_window_hi': {'category': 'input', 'description': 'upper edge of the Z prior mass window, GeV',
                         'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/mc/build_zprior_npz.py', 'pattern': r'"z": \((\d+)\.0, (\d+)\.0\)', 'group': 2, 'unique': True}},
    'prior_reweight_min': {'category': 'input', 'description': 'smallest pair-pT reweighting factor needed by the quarkonium priors (fit_anchors_v2 docstring)',
                           'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py', 'pattern': r'quarkonia need (\d+)-(\d+)x', 'group': 1, 'unique': True}},
    'prior_reweight_max': {'category': 'input', 'description': 'largest pair-pT reweighting factor needed by the quarkonium priors (fit_anchors_v2 docstring)',
                           'source': {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py', 'pattern': r'quarkonia need (\d+)-(\d+)x', 'group': 2, 'unique': True}},
}
for reg, arr in (('jpsi', 'jpsi'), ('psi2s', 'psi2s'), ('ups1s', 'ups1s'), ('z', 'z')):
    NEW_Q['prior_n_' + reg] = {'category': 'dataset', 'description': 'generator-prior pairs, %s' % reg,
                               'source': {'kind': 'npz', 'file': 'D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz', 'array': arr + '__m'}, 'expr': 'len(v)'}
REG = {'jpsi': (r'"jpsi":\s+dict\(m_edges=np\.arange\(2\.55, 3\.60, (0\.0005)\), fit=\((2\.60), (3\.55)\)'),
       'psi2s': (r'"psi2s": dict\(m_edges=np\.arange\(3\.45, 4\.10, (0\.0010)\), fit=\((3\.50), (4\.05)\)'),
       'ups1s': (r'"ups1s": dict\(m_edges=np\.arange\(9\.00, 9\.92, (0\.0010)\), fit=\((9\.10), (9\.86)\)'),
       'z': (r'"z":\s+dict\(m_edges=np\.arange\(72\.0, 112\.0, (0\.02)\), fit=\((76\.0), (106\.0)\)')}
for reg, pat in REG.items():
    src = {'kind': 'text', 'file': MA, 'pattern': pat, 'unique': True}
    NEW_Q['fitwin_%s_bin_mev' % reg] = {'category': 'input', 'description': '%s anchor histogram bin width, MeV' % reg,
                                         'source': dict(src, group=1), 'expr': 'v*1000'}
    NEW_Q['fitwin_%s_lo' % reg] = {'category': 'input', 'description': '%s anchor fit window lower edge, GeV' % reg, 'source': dict(src, group=2)}
    NEW_Q['fitwin_%s_hi' % reg] = {'category': 'input', 'description': '%s anchor fit window upper edge, GeV' % reg, 'source': dict(src, group=3)}
# 'round' is an occurrence key, not a quantity key
NEW_Q['pythia_version'].pop('round')

for k in NEW_Q:
    if k in Q:
        sys.exit('FAIL quantity exists: ' + k)
Q.update(NEW_Q)

# (locator, token, nth-in-locator, quantity[, round])
OCC = [
    ('using $74.6$ million opposite-sign', '74.6', 1, 'n_pairs_million'),
    ('using $74.6$ million opposite-sign', 'million', 1, 'unit_word_million'),
    ('pairs from CMS 2012 open data and only', '2012', 1, 'cms_data_year'),
    ('only through the three usable cells above 40~GeV', 'three', 1, 'n_highpt_usable_cells'),
    ('only through the three usable cells above 40~GeV', '40', 1, 'pt_edge_40'),
    ('at either of two expansion points', 'two', 1, 'two_expansion_points'),
    ('Training-seed scatter alone ($4.3\\%$ per cell) is thirteen times', '4.3', 1, 'seed_scatter_median_pct'),
    ('Training-seed scatter alone ($4.3\\%$ per cell) is thirteen times', 'thirteen', 1, 'scatter_over_quoted'),
    ('The results apply to muons with $p_T$ of 3.5--40~GeV', '3.5', 1, 'pt_edge_3p5'),
    ('The results apply to muons with $p_T$ of 3.5--40~GeV', '40', 1, 'pt_edge_40'),
    ('calibration uses the same two resonances', 'two', 1, 'two_resonances_calib'),
    ('projection valid for muon $p_T$ of 3.5--40~GeV', '3.5', 1, 'pt_edge_3p5'),
    ('projection valid for muon $p_T$ of 3.5--40~GeV', '40', 1, 'pt_edge_40'),
    ('The $J/\\psi$ has 19 usable anchors, of which the 12 with $5<\\overline{p_T}<40$~GeV enter', '19', 1, 'n_cells_usable'),
    ('The $J/\\psi$ has 19 usable anchors, of which the 12 with $5<\\overline{p_T}<40$~GeV enter', '12', 1, 'n_train_anchors'),
    ('The $J/\\psi$ has 19 usable anchors, of which the 12 with $5<\\overline{p_T}<40$~GeV enter', '5', 1, 'pt_edge_5'),
    ('The $J/\\psi$ has 19 usable anchors, of which the 12 with $5<\\overline{p_T}<40$~GeV enter', '40', 1, 'pt_edge_40'),
    ('from the three usable 40--200~GeV cells', 'three', 1, 'n_highpt_usable_cells'),
    ('fitted to the 12 training anchors, $(0.913\\%', '12', 1, 'n_train_anchors'),
    ('fitted to the 12 training anchors, $(0.913\\%', '0.913', 1, 'roch_fit_a0_pct'),
    ('$(0.913\\%,\\,3.40\\times10^{-4},\\,3.25\\times10^{-4})$', '3.40\\times10^{-4}', 1, 'roch_fit_b'),
    ('$(0.913\\%,\\,3.40\\times10^{-4},\\,3.25\\times10^{-4})$', '3.25\\times10^{-4}', 1, 'roch_fit_s_eta'),
    ('slope $s=0.406$ in $a_0(1+s\\eta^2)$ and $\\sigma_\\phi$ held at $10^{-4}$', '0.406', 1, 'roch_fit_eta_slope'),
    ('slope $s=0.406$ in $a_0(1+s\\eta^2)$ and $\\sigma_\\phi$ held at $10^{-4}$', '1', 1, 'formula_one'),
    ('slope $s=0.406$ in $a_0(1+s\\eta^2)$ and $\\sigma_\\phi$ held at $10^{-4}$', '10^{-4}', 1, 'fitted_point_s_phi_held'),
    ('$b$ is constrained only to $12\\%$ at $\\theta_0$ and $10\\%$ at the fitted point', '12', 1, 'b_marginal_train12_theta0'),
    ('$b$ is constrained only to $12\\%$ at $\\theta_0$ and $10\\%$ at the fitted point', '10', 1, 'b_marginal_train12_fitted'),
    ("histogram rows (11/20 against 15/20) is $-0.20$", '11', 1, 'network_hist_pass'),
    ("histogram rows (11/20 against 15/20) is $-0.20$", '20', 1, 'n_heldout_slices'),
    ("histogram rows (11/20 against 15/20) is $-0.20$", '15', 1, 'family_hist_pass'),
    ("histogram rows (11/20 against 15/20) is $-0.20$", '20', 2, 'n_heldout_slices'),
    ("histogram rows (11/20 against 15/20) is $-0.20$", '-0.20', 1, 'delivered_pass_diff'),
    ('$1.014$ & 12 trained, 4 in-domain', '12', 1, 'n_train_anchors'),
    ('$1.014$ & 12 trained, 4 in-domain', '4', 1, 'n_indomain_lowpt'),
    ('$J/\\psi$ cells (12 training and four in-domain)', '12', 1, 'n_train_anchors'),
    ('$J/\\psi$ cells (12 training and four in-domain)', 'four', 1, 'n_indomain_lowpt'),
    ('per-cell background subtraction ($67.5$--$67.7$~MeV)', '67.5', 1, 'fwhm_mixture_scaled'),
    ('per-cell background subtraction ($67.5$--$67.7$~MeV)', '67.7', 1, 'fwhm_signal_residual12'),
    ('gives opposite slopes for the two ensembles, $+0.124', 'two', 1, 'two_truth_ensembles'),
    ('gives opposite slopes for the two ensembles, $+0.124', '+0.124', 1, 'eta_slope_data_truth'),
    ('matched $p_T$ (37.4, 41.2 and 55.0~MeV', '37.4', 1, 'jpsi_matched_sigma_0'),
    ('matched $p_T$ (37.4, 41.2 and 55.0~MeV', '41.2', 1, 'jpsi_matched_sigma_1'),
    ('matched $p_T$ (37.4, 41.2 and 55.0~MeV', '55.0', 1, 'jpsi_matched_sigma_2'),
    ('an rms change of $1.6\\%$ over the', '1.6', 1, 'rebuild_pt_change_rms_pct'),
    ('($\\rho=4.1\\times10^{-5}$) into the fitted response', '4.1\\times10^{-5}', 1, 'cm_rho_low'),
    ('moves the closure from 21/36 to 2/36, and at $6.4\\%$ ($\\rho=4.1\\times10^{-3}$)', '2', 2, 'cm_pass_low'),
    ('moves the closure from 21/36 to 2/36, and at $6.4\\%$ ($\\rho=4.1\\times10^{-3}$)', '36', 2, 'cm_bins_low'),
    ('moves the closure from 21/36 to 2/36, and at $6.4\\%$ ($\\rho=4.1\\times10^{-3}$)', '6.4', 1, 'cm_amp_high_pct'),
    ('moves the closure from 21/36 to 2/36, and at $6.4\\%$ ($\\rho=4.1\\times10^{-3}$)', '4.1\\times10^{-3}', 1, 'cm_rho_high'),
    ('on 19 usable conditional mass spectra', '19', 1, 'n_cells_usable'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '0.98', 1, 'ref_eta_ratio_pred_min'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '1.01', 1, 'ref_eta_ratio_pred_max'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '2.2', 1, 'ref_eta_ratio_meas_min'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '2.5', 1, 'ref_eta_ratio_meas_max'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '4', 1, 'ref_n_within_10pct'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '19', 1, 'n_cells_usable'),
    ('width ratio of $0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells within $10\\%$', '10', 1, 'ten_percent_band'),
    # cell-set table
    ('grid & four $\\overline{|\\eta|}$ bins $\\times$ five $\\overline{p_T}$ bins & 20 &', 'four', 1, 'n_eta_bins'),
    ('grid & four $\\overline{|\\eta|}$ bins $\\times$ five $\\overline{p_T}$ bins & 20 &', 'five', 1, 'n_pt_bins'),
    ('grid & four $\\overline{|\\eta|}$ bins $\\times$ five $\\overline{p_T}$ bins & 20 &', '20', 1, 'n_cells_total'),
    ('grid without $1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV & 19 &', '1.8', 1, 'eta_edge_1p8'),
    ('grid without $1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV & 19 &', '2.4', 1, 'eta_edge_2p4'),
    ('grid without $1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV & 19 &', '40', 1, 'pt_edge_40'),
    ('grid without $1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV & 19 &', '200', 1, 'pt_edge_200'),
    ('grid without $1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV & 19 &', '19', 1, 'n_cells_usable'),
    ('training cells & $5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 12 &', '5', 1, 'pt_edge_5'),
    ('training cells & $5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 12 &', '40', 1, 'pt_edge_40'),
    ('training cells & $5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 12 &', '12', 1, 'n_train_anchors'),
    ('closure slices & $3.5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 16 & closure (12 trained, 4 in-domain)', '3.5', 1, 'pt_edge_3p5'),
    ('closure slices & $3.5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 16 & closure (12 trained, 4 in-domain)', '40', 1, 'pt_edge_40'),
    ('closure slices & $3.5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 16 & closure (12 trained, 4 in-domain)', '16', 1, 'closure_jpsi_n'),
    ('closure slices & $3.5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 16 & closure (12 trained, 4 in-domain)', '12', 1, 'n_train_anchors'),
    ('closure slices & $3.5<\\overline{p_T}<40$~GeV, all $\\overline{|\\eta|}$ & 16 & closure (12 trained, 4 in-domain)', '4', 2, 'n_indomain_lowpt'),
    ('closure slices & 16 $J/\\psi$, 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 36 & closure', '16', 1, 'closure_jpsi_n'),
    ('closure slices & 16 $J/\\psi$, 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 36 & closure', '10', 1, 'closure_psi2s_n'),
    ('closure slices & 16 $J/\\psi$, 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 36 & closure', '10', 2, 'closure_ups_n'),
    ('closure slices & 16 $J/\\psi$, 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 36 & closure', '36', 1, 'closure_total'),
    ('held-out benchmark & 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 20 &', '10', 1, 'closure_psi2s_n'),
    ('held-out benchmark & 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 20 &', '10', 2, 'closure_ups_n'),
    ('held-out benchmark & 10 $\\psi(2S)$, 10 $\\Upsilon(1S)$ & 20 &', '20', 1, 'n_heldout_slices'),
    ('training cells and the two $3.5$--$5$~GeV cells with $\\overline{|\\eta|}>1.2$ & 14 &', 'two', 1, 'n_indomain_extra_cells'),
    ('training cells and the two $3.5$--$5$~GeV cells with $\\overline{|\\eta|}>1.2$ & 14 &', '3.5', 1, 'pt_edge_3p5'),
    ('training cells and the two $3.5$--$5$~GeV cells with $\\overline{|\\eta|}>1.2$ & 14 &', '5', 2, 'pt_edge_5'),
    ('training cells and the two $3.5$--$5$~GeV cells with $\\overline{|\\eta|}>1.2$ & 14 &', '1.2', 1, 'eta_edge_1p2'),
    ('training cells and the two $3.5$--$5$~GeV cells with $\\overline{|\\eta|}>1.2$ & 14 &', '14', 1, 'lookup_in_sample_n'),
    ('training cells and the $3.5$--$5$~GeV cell with $0.6<\\overline{|\\eta|}<1.2$ & 13 &', '3.5', 1, 'pt_edge_3p5'),
    ('training cells and the $3.5$--$5$~GeV cell with $0.6<\\overline{|\\eta|}<1.2$ & 13 &', '5', 2, 'pt_edge_5'),
    ('training cells and the $3.5$--$5$~GeV cell with $0.6<\\overline{|\\eta|}<1.2$ & 13 &', '0.6', 1, 'eta_edge_0p6'),
    ('training cells and the $3.5$--$5$~GeV cell with $0.6<\\overline{|\\eta|}<1.2$ & 13 &', '1.2', 1, 'eta_edge_1p2'),
    ('training cells and the $3.5$--$5$~GeV cell with $0.6<\\overline{|\\eta|}<1.2$ & 13 &', '13', 1, 'gaussianity_cells'),
    ('A cell is one bin of the mean single-muon kinematics; a slice is one cell in one resonance window.', 'one', 1, 'one_cell_definition'),
    ('A cell is one bin of the mean single-muon kinematics; a slice is one cell in one resonance window.', 'one', 2, 'one_cell_definition'),
    ('A cell is one bin of the mean single-muon kinematics; a slice is one cell in one resonance window.', 'one', 3, 'one_window'),
    # anchor measurement
    ('$2.60$--$3.55$~GeV for the $J/\\psi$ in $0.5$~MeV bins', '2.60', 1, 'fitwin_jpsi_lo'),
    ('$2.60$--$3.55$~GeV for the $J/\\psi$ in $0.5$~MeV bins', '3.55', 1, 'fitwin_jpsi_hi'),
    ('$2.60$--$3.55$~GeV for the $J/\\psi$ in $0.5$~MeV bins', '0.5', 1, 'fitwin_jpsi_bin_mev'),
    ('$3.50$--$4.05$~GeV for the $\\psi(2S)$ and $9.10$--$9.86$~GeV for the $\\Upsilon(1S)$ in $1$~MeV bins', '3.50', 1, 'fitwin_psi2s_lo'),
    ('$3.50$--$4.05$~GeV for the $\\psi(2S)$ and $9.10$--$9.86$~GeV for the $\\Upsilon(1S)$ in $1$~MeV bins', '4.05', 1, 'fitwin_psi2s_hi'),
    ('$3.50$--$4.05$~GeV for the $\\psi(2S)$ and $9.10$--$9.86$~GeV for the $\\Upsilon(1S)$ in $1$~MeV bins', '9.10', 1, 'fitwin_ups1s_lo'),
    ('$3.50$--$4.05$~GeV for the $\\psi(2S)$ and $9.10$--$9.86$~GeV for the $\\Upsilon(1S)$ in $1$~MeV bins', '9.86', 1, 'fitwin_ups1s_hi'),
    ('for the $\\Upsilon(1S)$ in $1$~MeV bins, and $76$--$106$~GeV for the $Z$ in $20$~MeV bins', '1', 2, 'fitwin_ups1s_bin_mev'),
    ('for the $\\Upsilon(1S)$ in $1$~MeV bins, and $76$--$106$~GeV for the $Z$ in $20$~MeV bins', '76', 1, 'fitwin_z_lo'),
    ('for the $\\Upsilon(1S)$ in $1$~MeV bins, and $76$--$106$~GeV for the $Z$ in $20$~MeV bins', '106', 1, 'fitwin_z_hi'),
    ('for the $\\Upsilon(1S)$ in $1$~MeV bins, and $76$--$106$~GeV for the $Z$ in $20$~MeV bins', '20', 1, 'fitwin_z_bin_mev'),
    ('which lies between $-2.4\\%$ and $+0.3\\%$ of the peak yield in the 19 usable', '-2.4', 1, 'tail3_frac_min_pct'),
    ('which lies between $-2.4\\%$ and $+0.3\\%$ of the peak yield in the 19 usable', '+0.3', 1, 'tail3_frac_max_pct'),
    ('which lies between $-2.4\\%$ and $+0.3\\%$ of the peak yield in the 19 usable', '19', 1, 'n_cells_usable'),
    ('\\paragraph{Width estimators.} Three width estimators appear', 'Three', 1, 'three_width_estimators'),
    ('it starts from five initial widths between $0.4\\%$ and $6\\%$ of the mass', 'five', 1, 'n_fit_starts'),
    ('it starts from five initial widths between $0.4\\%$ and $6\\%$ of the mass', '0.4', 1, 'fit_start_min_pct'),
    ('it starts from five initial widths between $0.4\\%$ and $6\\%$ of the mass', '6', 1, 'fit_start_max_pct'),
    ('bounds $\\sigma$ below $0.15\\,m$ and requires at least 300 entries', '0.15', 1, 'fit_sigma_bound'),
    ('bounds $\\sigma$ below $0.15\\,m$ and requires at least 300 entries', '300', 1, 'fit_min_entries'),
    ('with a fixed $h=0.03\\,m_{\\rm PDG}$ ($93$~MeV at the $J/\\psi$)', '0.03', 1, 'soft_window_frac'),
    ('with a fixed $h=0.03\\,m_{\\rm PDG}$ ($93$~MeV at the $J/\\psi$)', '93', 1, 'soft_h_jpsi_mev'),
    ('which is why the closure is reported under two of them', 'two', 1, 'two_estimators'),
    ('onia processes of \\textsc{Pythia}~8.318', '8.318', 1, 'pythia_version', 'exact'),
    ('kept within $60<m_{\\mu\\mu}<120$~GeV', '60', 1, 'zprior_window_lo'),
    ('kept within $60<m_{\\mu\\mu}<120$~GeV', '120', 1, 'zprior_window_hi'),
    ('The prior contains $300{,}000$ $J/\\psi$,', '300{,}000', 1, 'prior_n_jpsi'),
    ('$270{,}805$ $\\psi(2S)$', '270{,}805', 1, 'prior_n_psi2s'),
    ('$17{,}262$ $\\Upsilon(1S)$ and $87{,}655$ $Z$ pairs', '17{,}262', 1, 'prior_n_ups1s'),
    ('$17{,}262$ $\\Upsilon(1S)$ and $87{,}655$ $Z$ pairs', '87{,}655', 1, 'prior_n_z'),
    ('It is used in two places only', 'two', 1, 'two_prior_uses'),
    ('the quarkonia need weights of 4--13, the $Z$ none', '4', 1, 'prior_reweight_min'),
    ('the quarkonia need weights of 4--13, the $Z$ none', '13', 1, 'prior_reweight_max'),
    ('it populates only five of the 20 grid cells', 'five', 1, 'prior_populated_cells'),
    ('it populates only five of the 20 grid cells', '20', 1, 'n_cells_total'),
]
add = []
for row in OCC:
    loc, tok, nth, qid = row[:4]
    if paper.count(loc) != 1:
        sys.exit('FAIL locator %d matches: %r' % (paper.count(loc), loc))
    pos, start = -1, 0
    for _ in range(nth):
        pos = loc.find(tok, start)
        if pos < 0:
            sys.exit('FAIL token %r nth %d not in %r' % (tok, nth, loc))
        start = pos + 1
    if qid not in Q:
        sys.exit('FAIL unknown quantity ' + qid)
    o = {'quantity': qid, 'anchor': loc, 'text': tok, 'nth': nth, 'round': row[4] if len(row) > 4 else 'auto',
         'section': 'round4 writing'}
    add.append(o)
occs.extend(add)
spec.setdefault('meta', {})['round4_writing'] = 'Claude 2026-11-05: %d quantities and %d occurrences added for the round-4 writing edit' % (len(NEW_Q), len(add))
MAP.with_suffix('.yaml.bak_claude_r4b').write_text(MAP.read_text(encoding='utf-8'), encoding='utf-8')
MAP.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('OK', len(NEW_Q), 'quantities,', len(add), 'occurrences')
