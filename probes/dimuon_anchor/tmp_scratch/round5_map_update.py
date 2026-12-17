
import csv, json, re, sys
from collections import defaultdict
import yaml

MAP = 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
PAPER = 'C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'
d = yaml.safe_load(open(MAP, encoding='utf-8'))
paper = open(PAPER, encoding='utf-8').read().splitlines()
rows = list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv', encoding='utf-8')))
byline = defaultdict(list)
for r in rows:
    r['line'] = int(r['line'])
    byline[r['line']].append(r)
byid = {r['occ_id']: r for r in rows}

def norm(s):
    return ' '.join(s.split())

def anchor_for(line):
    return norm(paper[line-1])

def nth_of(r):
    same = [x for x in byline[r['line']] if x['text'] == r['text']]
    return same.index(r) + 1

def add_q(name, desc, source=None, expr=None, category='result'):
    if name in d['quantities']:
        raise SystemExit('quantity exists: '+name)
    q = {'category': category, 'description': desc}
    if source is not None:
        q['source'] = source
    if expr is not None:
        q['expr'] = expr
    d['quantities'][name] = q

def add_occ(r, q):
    key = (r['line'], r['text'], nth_of(r))
    if key in assigned:
        raise SystemExit('duplicate assignment '+str(key))
    assigned[key] = q
    occ = {
        'quantity': q,
        'anchor': anchor_for(r['line']),
        'text': r['text'],
        'nth': nth_of(r),
        'round': 'auto',
        'section': r['section'],
    }
    d['occurrences'].append(occ)
    added.append((r['line'], r['text'], nth_of(r), q))

# new quantities
add_q('b_marginal_analytic_fitted', 'b marginal uncertainty at the fitted expansion point from the analytic Jacobian, 19 usable cells, percent',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json','path':['fisher_subsets','analytic_fitted|19_usable|measured','marginal_pct',1]})
add_q('a0_marginal_rho_free_fitted', 'a0 marginal uncertainty at the fitted point with sigma_c free, six-parameter Fisher matrix, percent of theta0',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json','path':['fisher6_fitted','a0_marg_pct_rho_free']})
add_q('a0_fixed_total_lo_pct', 'lower bound on a0 at fixed total width, percent',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json','path':['fixed_total','a0_lo_pct']})
add_q('a0_fixed_total_hi_pct', 'upper bound on a0 at fixed total width, percent',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json','path':['fixed_total','a0_hi_pct']})
add_q('n_subsets_4', 'number of four-cell subsets among the 19 usable cells',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/best_subsets.json','path':['m','4','n_subsets']})
add_q('res_net_train_pct', 'median absolute width residual of the network on the 12 training cells, percent',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/train_residuals_v26.json','path':['network_meanlim','summary','median_abs_ratio_minus_one_pct']})
add_q('res_family_train_pct', 'median absolute width residual of the five-parameter family on the 12 training cells, truth bins, percent',
      {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/train_residuals_v26.json','path':['family_5p','summary','median_abs_ratio_minus_one_pct']})
add_q('two_a0_denominator', 'the factor 2 in the constant-term contribution a0^2/2; formula structure', category='structural')
add_q('two_sigma_c_term', 'the factor 2 in the common-mode contribution 2 sigma_c^2; formula structure', category='structural')
add_q('two_common_terms', 'the two terms a0 and sigma_c that are exactly degenerate at theta0; formula structure', category='structural')

# per-cell anchor quantities
for k in range(20):
    for suffix, field, desc in [
        ('nwin','n_window','number of events in the fit window'),
        ('sigma','fit.sigma','fitted width'),
        ('sigmaerr','fit.sigma_err','fitted width error'),
        ('muoff','fit.mu','fitted peak position minus the PDG mass'),
    ]:
        name = 'anchor_%s_%02d' % (suffix, k)
        if field == 'n_window':
            expr = 'v[%d]["n_window"]' % k
        elif field == 'fit.mu':
            expr = '(v[%d]["fit"]["mu"] - q["jpsi_pdg_mass"])*1000.0' % k
        else:
            expr = 'v[%d]["fit"]["%s"]*1000.0' % (k, field.split('.')[-1])
        add_q(name, desc + ' for anchor cell index %d, MeV' % k if suffix != 'nwin' else desc + ' for anchor cell index %d' % k,
              {'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json','path':['regions','jpsi','slices']}, expr=expr)

# occurrence assignment
assigned = {}
added = []
done_ids = set()
unmapped = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json', encoding='utf-8'))['unmapped']
unmapped_ids = {u['occ_id'] for u in unmapped}

# table rows 1130..1149
tre = re.compile(r'^([0-9.]+)--([0-9.]+) & ([0-9.]+)--([0-9.]+) & ([0-9,]+) & ([0-9.]+) & ([0-9.]+) & (-?[0-9.]+) &')
for line in range(1130,1150):
    k = line-1130
    vals = byline[line]
    if len(vals) != 8:
        raise SystemExit('row %d has %d tokens' % (line,len(vals)))
    mapping = [
        ('eta_'+str(k), None),
    ]
    # eta low/high and pt low/high resolved by value
    def eta_q(x):
        return {'0.0':'eta_edge_0','0.6':'eta_edge_0p6','1.2':'eta_edge_1p2','1.8':'eta_edge_1p8','2.4':'eta_edge_2p4'}[x]
    def pt_q(x):
        return {'3.5':'pt_edge_3p5','5.0':'pt_edge_5','8.0':'pt_edge_8','15.0':'pt_edge_15','40.0':'pt_edge_40','200.0':'pt_edge_200'}[x]
    qs = [eta_q(vals[0]['text']), eta_q(vals[1]['text']), pt_q(vals[2]['text']), pt_q(vals[3]['text']),
          'anchor_nwin_%02d'%k, 'anchor_sigma_%02d'%k, 'anchor_sigmaerr_%02d'%k, 'anchor_muoff_%02d'%k]
    for r,q in zip(vals,qs):
        add_occ(r,q); done_ids.add(r['occ_id'])

# caption
cap = byline[1152]
if len(cap) != 7:
    raise SystemExit('caption tokens %d' % len(cap))
capq = ['eta_edge_1p8','eta_edge_2p4','pt_edge_40','pt_edge_200','threshold_rel_sigma_pct','threshold_yield','three_sigma']
for r,q in zip(cap,capq):
    add_occ(r,q); done_ids.add(r['occ_id'])

# non-table explicit assignment
spec = {
 (22,'two',1):'two_muons',
 (24,'0.12',1):'fitted_a0',
 (25,'1.9',1):'b_marginal_analytic_fitted',
 (25,'two',1):'two_expansion_points',
 (27,'2',1):'two_sigma_c_term',
 (29,'0.14',1):'a0_fixed_total_lo_pct',
 (29,'0.91',1):'a0_fixed_total_hi_pct',
 (277,'one',1):'one_common_mode',
 (293,'two',1):'two_muons',
 (295,'2',1):'two_a0_denominator',
 (296,'2',1):'two_sigma_c_term',
 (296,'two',1):'two_common_terms',
 (299,'0.12',1):'fitted_a0',
 (299,'2.6',1):'a0_marginal_rho_free_fitted',
 (300,'0.64',1):'cm_bound_pct',
 (301,'0.14',1):'a0_fixed_total_lo_pct',
 (302,'0.91',1):'a0_fixed_total_hi_pct',
 (303,'0.17',1):'a0_marginal',
 (303,'0.12',1):'fitted_a0',
 (351,'3876',1):'n_subsets_4',
 (355,'four',1):'best_four_cells',
 (355,'0',1):'eta_edge_0',
 (355,'0.6',1):'eta_edge_0p6',
 (355,'3.5',1):'pt_edge_3p5',
 (355,'5',1):'pt_edge_5',
 (355,'0',2):'eta_edge_0',
 (355,'0.6',2):'eta_edge_0p6',
 (355,'40',1):'pt_edge_40',
 (355,'200',1):'pt_edge_200',
 (355,'1.2',1):'eta_edge_1p2',
 (355,'1.8',1):'eta_edge_1p8',
 (355,'8',1):'pt_edge_8',
 (355,'15',1):'pt_edge_15',
 (355,'1.8',2):'eta_edge_1p8',
 (355,'2.4',1):'eta_edge_2p4',
 (355,'15',2):'pt_edge_15',
 (355,'40',2):'pt_edge_40',
 (459,'12',1):'n_train_anchors',
 (460,'0.47',1):'res_net_train_pct',
 (460,'4.1',1):'res_family_train_pct',
 (461,'0.35',1):'median_anchor_err_pct',
 (894,'four',1):'four_parameter_analysis',
 (921,'2',1):'two_sigma_c_term',
 (1075,'630',1):'best_step',
 (1075,'700',1):'steps',
}

for r in rows:
    key=(r['line'],r['text'],nth_of(r))
    if key in spec:
        if r['occ_id'] not in unmapped_ids:
            raise SystemExit('spec token not unmapped: '+str(key))
        add_occ(r,spec[key]); done_ids.add(r['occ_id'])

missing=[u for u in unmapped if u['occ_id'] not in done_ids]
if missing:
    print('MISSING',len(missing)); print([(u['occ_id'],u['line'],u['text']) for u in missing][:50]); raise SystemExit(1)
print('added',len(added),'quantities',len(d['quantities']),'occurrences',len(d['occurrences']))
# uniqueness checks
normpaper=norm(open(PAPER,encoding='utf-8').read())
for line in range(1130,1150):
    a=anchor_for(line)
    if normpaper.count(a)!=1:
        raise SystemExit('anchor not unique line '+str(line)+' count '+str(normpaper.count(a)))
print('anchor uniqueness ok')
yaml.safe_dump(d, open(MAP,'w',encoding='utf-8'), sort_keys=False, width=100000, allow_unicode=True)
print('written')
