"""Register the numbers introduced by tmp/claude_round8_paper_20261107.py.

Every marked token [[x]] in an anchor below becomes one occurrence; any existing
occurrence covering the same span (e.g. a reanchor guess) is replaced.
"""
import re
import sys
import yaml
from pathlib import Path
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools')
import check_paper_numbers as cpn

MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
chk = cpn.Checker(MAP)
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
Q, occs = d['quantities'], d['occurrences']
paper = chk.collapsed

ML = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'


def J(f, path):
    return {'kind': 'json', 'file': ML + f, 'path': path}


def add_q(name, desc, source=None, expr=None, cat='result', reason=None):
    assert name not in Q, name
    spec = {'category': cat, 'description': desc}
    if source:
        spec['source'] = source
    if expr:
        spec['expr'] = expr
    if reason:
        spec['reason'] = reason
    Q[name] = spec


FE = {'g2': 'fisher_error_sensitivity.json', 'r8n': 'fisher_error_round8_nominal.json',
      'r8vb': 'fisher_error_round8_variant_base.json', 'r8nb': 'fisher_error_round8_nominal_base.json'}
FE_DESC = {'g2': 'theta0, bootstrap x background errors', 'r8n': 'FSR-consistent point, inflated errors',
           'r8vb': 'FSR-variant point, measured errors', 'r8nb': 'FSR-consistent point, measured errors'}
for k, f in FE.items():
    add_q('fe_%s_marg' % k, 'Fisher marginals (a0, b, sigma_eta, sigma_phi) pct; ' + FE_DESC[k],
          J(f, ['marginals_with_syst_pct']), cat='helper')
    add_q('fe_%s_best4' % k, 'best four-cell subset over floor; ' + FE_DESC[k], J(f, ['best4_over_floor_with_syst']))
    add_q('fe_%s_median4' % k, 'median four-cell subset over floor; ' + FE_DESC[k], J(f, ['median4_over_floor_with_syst']))
ks = list(FE)
L = lambda tmpl: '[' + ', '.join(tmpl % k for k in ks) + ']'
add_q('a0_marg_range_hi', 'largest a0 marginal over expansion points / error models / FSR, pct',
      expr='max(%s)' % L('q["fe_%s_marg"][0]'))
add_q('b_marg_range_lo', 'smallest b marginal over the four Fisher variants, pct', expr='min(%s)' % L('q["fe_%s_marg"][1]'))
add_q('b_marg_range_hi', 'largest b marginal over the four Fisher variants, pct', expr='max(%s)' % L('q["fe_%s_marg"][1]'))
add_q('best4_var_lo', 'smallest best-four ratio over the four Fisher variants', expr='min(%s)' % L('q["fe_%s_best4"]'))
add_q('best4_var_hi', 'largest best-four ratio over the four Fisher variants and the delivered scaling',
      expr='max(%s + [q["scaling_best4"]])' % L('q["fe_%s_best4"]'))
add_q('median4_var_lo', 'smallest median-four ratio over the four Fisher variants', expr='min(%s)' % L('q["fe_%s_median4"]'))
add_q('median4_var_hi', 'largest median-four ratio over the four Fisher variants', expr='max(%s)' % L('q["fe_%s_median4"]'))
add_q('g2_a0_marg', 'a0 marginal at theta0 with inflated errors, pct', expr='q["fe_g2_marg"][0]')
add_q('g2_b_marg', 'b marginal at theta0 with inflated errors, pct', expr='q["fe_g2_marg"][1]')
add_q('g2_seta_marg', 'sigma_eta marginal at theta0 with inflated errors, pct', expr='q["fe_g2_marg"][2]')
add_q('g2_sphi_marg', 'sigma_phi marginal at theta0 with inflated errors, pct', expr='q["fe_g2_marg"][3]')
add_q('r8n_a0_marg', 'a0 marginal at the FSR-consistent point, inflated errors, pct', expr='q["fe_r8n_marg"][0]')
add_q('r8n_b_marg', 'b marginal at the FSR-consistent point, inflated errors, pct', expr='q["fe_r8n_marg"][1]')
add_q('r8nb_a0_marg', 'a0 marginal at the FSR-consistent point, measured errors, rho fixed, pct',
      J('fsr_fisher_round8_nominal.json', ['shifted', 'a0_marg_pct_rho_fixed']))
add_q('r8nb_b_marg', 'b marginal at the FSR-consistent point, measured errors, pct',
      J('fsr_fisher_round8_nominal.json', ['shifted', 'marginals_pct_free_rho', 1]))
add_q('bootstrap_multiplier', 'median bootstrap / single-fit error over the six G2.1 cells',
      J('fisher_error_sensitivity.json', ['meta', 'bootstrap_multiplier']))
add_q('bootstrap_n_cells', 'cells in the event-level bootstrap (meta.bootstrap_multiplier_note of fisher_error_sensitivity.json)',
      cat='structural', reason='six G2.1 cells, stated in the artifact note')
add_q('two_further_inputs', 'expository count (error model, FSR)', cat='structural', reason='expository count')
add_q('two_error_models', 'measured and inflated per-cell error models', cat='structural', reason='expository count')
add_q('one_cell_change', 'best-four optimum changes by one cell', cat='structural', reason='read off best4 cell lists')
add_q('one_construction', 'one truth construction for headline numbers', cat='structural', reason='expository count')
add_q('a0_protocol_pct', 'protocol-matched family a0, median over fits, pct',
      J('protocol_matched_benchmark.json', ['fits']), expr='float(np.median([f["params"]["a0"] for f in v]))*100')
add_q('s_protocol', 'protocol-matched family eta slope, median over fits',
      J('protocol_matched_benchmark.json', ['fits']), expr='float(np.median([f["params"]["eta_slope"] for f in v]))')
add_q('a0_fsr_pct', 'FSR-consistent family a0, median over fits, pct',
      J('fsr_consistent_round8.json', ['nominal', 'fits']), expr='float(np.median([f["params"]["a0"] for f in v]))*100')
add_q('s_fsr', 'FSR-consistent family eta slope, median over fits',
      J('fsr_consistent_round8.json', ['nominal', 'fits']), expr='float(np.median([f["params"]["eta_slope"] for f in v]))')
add_q('a0_fsr_shift_pct', 'relative drop of fitted a0 when FSR is in the truth, pct',
      expr='(1 - q["a0_fsr_pct"]/q["a0_protocol_pct"])*100', cat='derived')
add_q('a0_fixed_total_fsr_lo_pct', 'fixed-total a0 interval lower edge with FSR in truth, pct',
      J('fsr_consistent_round8.json', ['fixed_total_nominal', 'a0_lo_pct']))
add_q('a0_fixed_total_fsr_hi_pct', 'fixed-total a0 interval upper edge with FSR in truth, pct',
      J('fsr_consistent_round8.json', ['fixed_total_nominal', 'a0_hi_pct']))
NET = J('fsr_consistent_round8.json', ['network'])
for nm, key, fn, desc in (
        ('fsr_net_hist_min', 'closure", "n_pass', 'min', 'FSR network histogram closure, min over seeds'),
        ('fsr_net_hist_max', 'closure", "n_pass', 'max', 'FSR network histogram closure, max over seeds'),
        ('fsr_net_soft_min', 'soft_closure", "pass_soft_fit', 'min', 'FSR network soft closure, min over seeds'),
        ('fsr_net_soft_max', 'soft_closure", "pass_soft_fit', 'max', 'FSR network soft closure, max over seeds'),
        ('fsr_net_hsoft_min', 'heldout_soft", "pass', 'min', 'FSR network held-out soft passes, min over seeds'),
        ('fsr_net_hsoft_max', 'heldout_soft", "pass', 'max', 'FSR network held-out soft passes, max over seeds'),
        ('fsr_net_hhist_min', 'heldout_hist", "pass', 'min', 'FSR network held-out histogram passes, min over seeds')):
    a, b = key.split('", "')
    add_q(nm, desc, NET, expr='%s(r["%s"]["%s"] for r in v)' % (fn, a, b))
add_q('fsr_n_seeds', 'FSR network seeds', NET, expr='len(v)')
add_q('fsr_family_hsoft', 'FSR family held-out soft passes',
      J('fsr_consistent_round8.json', ['nominal', 'table1', 'soft', 'pass']))
add_q('fsr_family_hhist', 'FSR family held-out histogram passes',
      J('fsr_consistent_round8.json', ['nominal', 'table1', 'hist', 'pass']))
add_q('fsr_hhist_lo', 'held-out histogram passes with FSR truth, min over family and seeds',
      expr='min(q["fsr_net_hhist_min"], q["fsr_family_hhist"])')
add_q('fsr_hhist_hi', 'held-out histogram passes with FSR truth, max over family and seeds', NET,
      expr='max([q["fsr_family_hhist"]] + [r["heldout_hist"]["pass"] for r in v])')
add_q('fsr_paired_delta', 'family minus network soft pass fraction, median over seeds',
      J('fsr_consistent_round8.json', ['nominal', 'paired_vs_network', 'soft', 'median_delta_pass']))
add_q('fsr_mcnemar_p', 'McNemar p, soft held-out, median over seeds',
      J('fsr_consistent_round8.json', ['nominal', 'paired_vs_network', 'soft', 'mcnemar_p_median']))
PK = 'fsr_peak_shift_round8_nominal.json'
for r, nm in (('jpsi', 'jpsi'), ('ups1s', 'ups')):
    add_q('fsr_shift_%s_mev' % nm, 'FSR peak shift magnitude, %s, MeV' % r, J(PK, ['regions', r, 'shift_mev']), expr='abs(v)')
    add_q('fsr_shift_%s_frac_pct' % nm, 'FSR peak shift over anchor offset from PDG, %s, pct' % r,
          J(PK, ['regions', r]), expr='100*v["shift_mev"]/v["anchor"]["mu_minus_pdg_mev"]')
KN = J('fsr_kernel_round8_nominal.json', ['regions', 'jpsi', 'pt_points'])
add_q('fsr_p5_min', 'gun kernel fifth percentile of x, J/psi, min over pT points', KN, expr='min(p["p5"] for p in v)')
add_q('fsr_p5_max', 'gun kernel fifth percentile of x, J/psi, max over pT points', KN, expr='max(p["p5"] for p in v)')
for i, pt in enumerate((2, 10, 30)):
    add_q('gun_pt_%d' % pt, 'gun transverse momentum point %d, GeV' % i,
          J('fsr_kernel_round8_nominal.json', ['regions', 'jpsi', 'pt_points', i, 'pt_in_GeV']), cat='input')
add_q('gun_n_events', 'decays per gun point (all rows equal)', J('fsr_gun_check.json', ['rows']),
      expr='min(r["n_events"] for r in v) if min(r["n_events"] for r in v) == max(r["n_events"] for r in v) else -1', cat='input')
PN = 'prior_neff_round8.json'
add_q('prior_n_selected_jpsi', 'J/psi prior pairs passing the data single-muon acceptance',
      J(PN, ['regions', 'jpsi', 'old', 'c', 'n_selected']))
add_q('prior_neff_max_jpsi', 'largest J/psi cell effective sample size', J(PN, ['regions', 'jpsi', 'old', 'c', 'rows']),
      expr='max(r["neff"] for r in v)')
add_q('prior_neff_pt2_min', 'smallest J/psi N_eff at 8<pT<15', J(PN, ['regions', 'jpsi', 'old', 'c', 'rows']),
      expr='min(r["neff"] for r in v if r["ipt"] == 2)')
add_q('prior_neff_pt2_max', 'largest J/psi N_eff at 8<pT<15', J(PN, ['regions', 'jpsi', 'old', 'c', 'rows']),
      expr='max(r["neff"] for r in v if r["ipt"] == 2)')
add_q('prior_usable_psi2s', 'psi(2S) prior cells with N_eff >= 100', J(PN, ['regions', 'psi2s', 'old', 'c', 'usable_cells']), expr='len(v)')
add_q('prior_usable_ups', 'Upsilon(1S) prior cells with N_eff >= 100', J(PN, ['regions', 'ups1s', 'old', 'c', 'usable_cells']), expr='len(v)')
add_q('prior_neff_threshold', 'N_eff threshold for a usable prior cell (code/ml prior N_eff script)',
      {'kind': 'constant', 'value': 100}, cat='input')
PA = 'prior_arm_round8_noqed.json'
for i in range(3):
    add_q('prior_arm_pass_s%d' % i, 'prior-truth retrain closure passes, seed %d' % i, J(PA, ['rows', i, 'n_pass']))
add_q('prior_arm_n_seeds', 'prior-truth retrain seeds', J(PA, ['rows']), expr='len(v)')

T = [  # anchor template, quantity per marker (in order)
 (r"momentum resolution, $a_0$, to $0.12$--$[[0.75]]\%$ and its $p_T$ slope $b$ to $[[1.5]]$--$[[3.2]]\%$ of their values, the ranges spanning two expansion points, [[two]] per-cell error models",
  ['a0_marg_range_hi', 'b_marg_range_lo', 'b_marg_range_hi', 'two_error_models']),
 (r"lowers the fitted $a_0$ from $[[0.90]]\%$ to $[[0.55]]\%$, and without an assumed $|\eta|$ dependence $a_0$ is bounded only to $[[0]]$--$0.91\%$",
  ['a0_protocol_pct', 'a0_fsr_pct', 'a0_fixed_total_fsr_lo_pct']),
 (r"come within a factor $1.13$--$[[1.23]]$ of the 19-cell floor, and the median four are $[[32]]$--$[[51]]$ times worse.",
  ['best4_var_hi', 'median4_var_lo', 'scaling_median']),
 (r"[[Two]] further inputs move these numbers.", ['two_further_inputs']),
 (r"an event-level bootstrap of [[six]] cells finds them low by a median factor $[[1.42]]$",
  ['bootstrap_n_cells', 'bootstrap_multiplier']),
 (r"the marginals at $\theta_0$ become $[[0.60]]\%$, $[[3.2]]\%$, $[[142]]\%$ and about $[[1300]]\%$",
  ['g2_a0_marg', 'g2_b_marg', 'g2_seta_marg', ('g2_sphi_marg', 'sig2')]),
 (r"the family refit moves from $a_0=[[0.90]]\%$, $s=[[0.43]]$ to $a_0=[[0.55]]\%$, $s=[[0.80]]$; at that point the $a_0$ marginal is $[[0.23]]\%$ with the measured errors and $[[0.75]]\%$ with the inflated ones, and $b$ is constrained to $[[1.5]]\%$ and $[[2.9]]\%$.",
  ['a0_protocol_pct', 's_protocol', 'a0_fsr_pct', 's_fsr', 'r8nb_a0_marg', 'r8n_a0_marg', 'r8nb_b_marg', 'r8n_b_marg']),
 (r"fixed-total-width interval for $a_0$ becomes $[[0]]$--$[[0.55]]\%$.",
  ['a0_fixed_total_fsr_lo_pct', 'a0_fixed_total_fsr_hi_pct']),
 (r"the optimum can change by [[one]] cell while its ratio to the floor stays within $[[1.18]]$--$[[1.23]]$, and the median [[four]] are $[[32]]$--$[[42]]$ times worse.",
  ['one_cell_change', 'best4_var_lo', 'best4_var_hi', 'best_four_cells', 'median4_var_lo', 'median4_var_hi']),
 (r"moves the histogram count to [[7]]--[[9]]/[[36]] (Sec.",
  ['fsr_net_hist_min', 'fsr_net_hist_max', 'closure_total']),
 (r"Of $[[300{,}000]]$ generated $J/\psi$ pairs, $[[576]]$ pass the single-muon acceptance of the data ($p_T>[[3.5]]$~GeV, $|\eta|<[[2.4]]$); after reweighting in pair $p_T$ their effective sample size is at most $[[91]]$ in any $J/\psi$ cell and $[[3]]$--$[[7]]$ at $[[8]]<\overline{p_T}<[[15]]$~GeV, and only [[three]] $\psi(2S)$ and [[eight]] $\Upsilon(1S)$ cells reach an effective sample size of [[100]]. Retraining on that prior closes [[16]], [[21]] and [[12]] of [[36]] slices in [[three]] seeds.",
  ['prior_n_jpsi', 'prior_n_selected_jpsi', 'pt_edge_3p5', 'eta_edge_2p4', 'prior_neff_max_jpsi', 'prior_neff_pt2_min',
   'prior_neff_pt2_max', 'pt_edge_8', 'pt_edge_15', 'prior_usable_psi2s', 'prior_usable_ups', 'prior_neff_threshold',
   'prior_arm_pass_s0', 'prior_arm_pass_s1', 'prior_arm_pass_s2', 'closure_total', 'prior_arm_n_seeds']),
 (r"from \textsc{Pythia}~[[8.318]] with QED radiation in hadronic decays", ['pythia_version']),
 (r"its fifth percentile is $[[0.981]]$--$[[0.982]]$ for the $J/\psi$ at [[2]], [[10]] and [[30]]~GeV.",
  ['fsr_p5_min', 'fsr_p5_max', 'gun_pt_2', 'gun_pt_10', 'gun_pt_30']),
 (r"moves down by $[[2.5]]$~MeV at the $J/\psi$ and $[[6.9]]$~MeV at the $\Upsilon(1S)$, $[[62]]\%$ and $[[51]]\%$ of the anchor peak offsets",
  ['fsr_shift_jpsi_mev', 'fsr_shift_ups_mev', 'fsr_shift_jpsi_frac_pct', 'fsr_shift_ups_frac_pct']),
 (r"Retraining the network on that truth ([[three]] seeds) leaves the training-consistent closure at [[29]]--[[33]]/[[36]] but moves the histogram closure from [[21]]/[[36]] to [[7]]--[[9]]/[[36]]:",
  ['fsr_n_seeds', 'fsr_net_soft_min', 'fsr_net_soft_max', 'closure_total', 'closure_hist_pass', 'closure_total',
   'fsr_net_hist_min', 'fsr_net_hist_max', 'closure_total']),
 (r"family [[16]]/[[20]], network [[14]]--[[17]]/[[20]], paired pass difference $[[+0.05]]$ with McNemar $p=[[1.0]]$ --- while the histogram rows fall to [[2]]--[[5]]/[[20]]",
  ['fsr_family_hsoft', 'n_heldout_slices', 'fsr_net_hsoft_min', 'fsr_net_hsoft_max', 'n_heldout_slices', 'fsr_paired_delta',
   'fsr_mcnemar_p', 'fsr_hhist_lo', 'fsr_hhist_hi', 'n_heldout_slices']),
 (r"every headline number uses [[one]] construction", ['one_construction']),
 (r"moves the fitted $a_0$ by $[[39]]\%$", ['a0_fsr_shift_pct']),
 (r"1.13--[[1.23]] of the 19-cell floor, the median four are [[32]]--[[51]] times worse",
  ['best4_var_hi', 'median4_var_lo', 'scaling_median']),
 (r"scatter the per-cell width by $[[4.3]]\%$, and the histogram count moves from [[21]]/[[36]] to [[7]]--[[9]]/[[36]] when",
  ['seed_scatter_median_pct', 'closure_hist_pass', 'closure_total', 'fsr_net_hist_min', 'fsr_net_hist_max', 'closure_total']),
 (r"has an effective sample size below [[100]] in every $J/\psi$ cell", ['prior_neff_threshold']),
 (r"from \textsc{Pythia}~[[8.318]] with \texttt{HadronLevel:QED}", ['pythia_version']),
 (r"with $p_T$ of [[2]], [[10]] or [[30]]~GeV and decayed to $\mu^+\mu^-$, with $[[200{,}000]]$ decays per point.",
  ['gun_pt_2', 'gun_pt_10', 'gun_pt_30', 'gun_n_events']),
]

new = []
spans = []
for tmpl, qs in T:
    anchor = tmpl.replace('[[', '').replace(']]', '')
    a = cpn.collapse(anchor)
    assert paper.count(a) == 1, ('anchor count %d' % paper.count(a), a[:80])
    s0 = paper.find(a)
    marks = []
    clean = ''
    i = 0
    while i < len(tmpl):
        if tmpl.startswith('[[', i):
            j = tmpl.index(']]', i)
            marks.append((len(clean), tmpl[i + 2:j]))
            clean += tmpl[i + 2:j]
            i = j + 2
        else:
            clean += tmpl[i]
            i += 1
    assert clean == anchor and len(marks) == len(qs), (len(marks), len(qs), tmpl[:60])
    for (pos, tok), qq in zip(marks, qs):
        q, mode = (qq if isinstance(qq, tuple) else (qq, 'auto'))
        assert q in Q, q
        nth, k = 0, -1
        while True:
            k = a.find(tok, k + 1)
            assert k >= 0
            nth += 1
            if k == pos:
                break
        o = {'quantity': q, 'anchor': a, 'text': tok, 'nth': nth, 'round': mode, 'section': 'round8'}
        new.append(o)
        spans.append((chk.idx[s0 + pos], chk.idx[s0 + pos + len(tok) - 1] + 1))

keep, dropped = [], 0
for o in occs:
    rec, span = chk.check_one(o)
    if span and any(span[0] < b and a_ < span[1] for a_, b in spans):
        dropped += 1
        continue
    keep.append(o)
occs[:] = keep + new
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('dropped', dropped, 'added', len(new))
