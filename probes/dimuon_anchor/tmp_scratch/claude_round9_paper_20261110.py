"""Round-9 paper update (Claude, 2026-11-10).

The injection test (results/ml/hist_estimator_injection_round9.json) shows the
delivered histogram estimator is unbiased for both the FSR-free and the
FSR-dressed truth (median 1.003 / 1.001), so the FSR-truth histogram drop is a
line-shape difference, not an estimator artefact. This restores the FSR
histogram numbers with that reading, replaces the round-8b sentence that blamed
the estimator, documents the estimator's flat level and normalisation in
Methods, and adds the independent kernel cross-check.
"""
import re
import sys
import yaml
from pathlib import Path
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools')
import check_paper_numbers as cpn

P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
s = P.read_text(encoding='utf-8')


def wpat(x):
    return re.escape(re.sub(r'\s+', ' ', x.strip())).replace(r'\ ', r'\s+')


def rep(old, new, tag):
    global s
    m = list(re.finditer(wpat(old), s))
    if len(m) != 1:
        sys.exit('FAIL %s: %d matches' % (tag, len(m)))
    s = s[:m[0].start()] + new + s[m[0].end():]


def counts(t):
    return [t.count(k) for k in (r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation')]


before = counts(s)
rep(r"""A kernel taken
from a full production sample and binned in pair $p_T$ does depend on $p_T$;
the origin of that dependence is not established, and that kernel is not
used.""",
    r"""An
independently generated production sample agrees with these fifth percentiles
to $0.0013$ below an onium $p_T$ of 15~GeV and differs by up to $0.0033$ above
it; kernels taken from production samples and binned in pair $p_T$ depend on
$p_T$, the origin of that dependence is not established, and they are not
used.""", 'kernel crosscheck')
rep(r"""The histogram estimator is not quoted for this truth. It adds
to the simulated histogram a flat background level taken from the outer bins of
the data histogram and normalises the simulation to the fitted Gaussian yield of
the data, so a radiative tail in the simulation is weighted differently from the
same tail in data; a background shape fixed from the data fit, or a line shape
with a radiative tail shared by data and simulation, is needed first.""",
    r"""The histogram fit does not hold: it closes 7--9/36 against 21/36, and
on the held-out resonances 5/20 for the family and 2--3/20 for the network. The
estimator is not the cause; in the injection test of Sec.~\ref{sec:methods} it
returns a median ratio of $1.001$ for this truth. With the radiation drawn from
the kernel, the simulated line shape outside the core differs from the data more
than it does when the response absorbs the radiation, and the soft-core loss,
which down-weights everything beyond the core, does not constrain it.""", 'fsr hist')
rep(r"""and the histogram estimator, as built, cannot be
applied once the radiation is in the truth.""",
    r"""and once the radiation is drawn into the truth the
histogram count falls from 21/36 to 7--9/36 while the soft-core count holds, a
line-shape difference that the soft-core loss does not constrain.""", 'discussion')
rep(r"""bounds
$\sigma$ below $0.15\,m$ and requires at least 300 entries.""",
    r"""bounds
$\sigma$ below $0.15\,m$ and requires at least 300 entries. Before the fit the
simulated histogram is scaled to the fitted Gaussian yield of the data and given
a flat background equal to the median of the outer $15\%$ of the data bins at
each end. An injection test checks this estimator: pseudo-data simulated with
the delivered response, scaled to each cell's data yield, given the fitted data
background and Poisson fluctuations (20 replicas), are compared with an
independent simulation in the 36 closure cells. The median ratio is $1.003$
without final-state radiation in the truth and $1.001$ with it; no cell deviates
by more than $5\%$ without it, and two $\Upsilon(1S)$ cells at
$|\eta|>1.2$ do with it.""", 'methods estimator')
assert counts(s) == before
for bad in ('not quoted for this truth', 'as built, cannot be'):
    assert bad not in s, bad
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)

# ---------------- number map ----------------
chk = cpn.Checker(MAP)
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
Q, occs = d['quantities'], d['occurrences']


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


ML = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'
J = lambda f, path: {'kind': 'json', 'file': ML + f, 'path': path}
NET = J('fsr_consistent_round8.json', ['network'])
add_q('fsr_net_hist_min', 'FSR network histogram closure, min over seeds', NET, 'min(r["closure"]["n_pass"] for r in v)')
add_q('fsr_net_hist_max', 'FSR network histogram closure, max over seeds', NET, 'max(r["closure"]["n_pass"] for r in v)')
add_q('fsr_net_hhist_min', 'FSR network held-out histogram passes, min over seeds', NET, 'min(r["heldout_hist"]["pass"] for r in v)')
add_q('fsr_net_hhist_max', 'FSR network held-out histogram passes, max over seeds', NET, 'max(r["heldout_hist"]["pass"] for r in v)')
add_q('fsr_family_hhist', 'FSR family held-out histogram passes (representative seed, as table1)',
      J('fsr_consistent_round8.json', ['nominal', 'table1', 'hist', 'pass']))
INJ = 'hist_estimator_injection_round9.json'
add_q('inj_median_nofsr', 'injection test, delivered hist estimator, median of slice medians, FSR-free truth',
      J(INJ, ['summary', 'no_fsr', 'old_flat_gauss', 'median_of_slice_medians']))
add_q('inj_median_fsr', 'injection test, delivered hist estimator, median of slice medians, FSR truth',
      J(INJ, ['summary', 'fsr_nominal', 'old_flat_gauss', 'median_of_slice_medians']))
add_q('inj_ndev_nofsr', 'injection test, unique cells off by >5%, FSR-free truth',
      J(INJ, ['summary', 'no_fsr', 'old_flat_gauss', 'n_dev_gt_5pct_unique']))
add_q('inj_ndev_fsr', 'injection test, unique cells off by >5%, FSR truth',
      J(INJ, ['summary', 'fsr_nominal', 'old_flat_gauss', 'n_dev_gt_5pct_unique']))
add_q('inj_n_rep', 'injection test Poisson replicas', J(INJ, ['n_rep']), cat='input')
add_q('inj_n_cells', 'injection test unique cells', J(INJ, ['n_unique_cells']))
add_q('inj_dev_threshold_pct', 'deviation threshold used in the injection summary (key n_dev_gt_5pct), percent',
      {'kind': 'constant', 'value': 5}, cat='input')
add_q('inj_fail_cells_eta_min', 'lowest |eta| edge of the cells failing the FSR-truth injection',
      J(INJ, ['slices']),
      expr='min([0.0, 0.6, 1.2, 1.8, 2.4][s["ieta"]] for s in v if abs(s["truths"]["fsr_nominal"]["estimators"]["old_flat_gauss"]["median"] - 1) > 0.05)')
add_q('inj_fail_cells_all_ups', 'all failing FSR-truth injection cells are Upsilon(1S) (1 = yes)', J(INJ, ['slices']),
      expr='float(all(s["region"] == "ups1s" for s in v if abs(s["truths"]["fsr_nominal"]["estimators"]["old_flat_gauss"]["median"] - 1) > 0.05))',
      cat='derived')
add_q('hist_bkg_outer_frac_pct', 'fraction of data bins at each end used for the flat level, percent',
      {'kind': 'text', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/hist_estimator.py', 'pattern': r'int\((0\.\d+) \* nb\)', 'group': 1, 'unique': False},
      expr='float(v)*100', cat='input')
KC = 'fsr_kernel_crosscheck_round9.json'
add_q('kernel_xcheck_lo', 'max |p5 gun - independent sample| below onium pT 15 GeV', J(KC, ['rows']),
      expr='max(r["abs_difference"] for r in v if r["abs_difference"] is not None and r["pt_bin"] != "[15,inf)")')
add_q('kernel_xcheck_hi', 'max |p5 gun - independent sample| at onium pT >= 15 GeV', J(KC, ['rows']),
      expr='max(r["abs_difference"] for r in v if r["pt_bin"] == "[15,inf)")')
add_q('kernel_xcheck_pt_edge', 'onium pT edge of the independent sample binning, GeV', J(KC, ['rows', 2, 'pt_bin']),
      expr='float(v.strip("[)").split(",")[0])', cat='input')

T = [
 (r"agrees with these fifth percentiles to $[[0.0013]]$ below an onium $p_T$ of [[15]]~GeV and differs by up to $[[0.0033]]$ above it",
  [('kernel_xcheck_lo', 'sig2'), 'kernel_xcheck_pt_edge', ('kernel_xcheck_hi', 'sig2')]),
 (r"The histogram fit does not hold: it closes [[7]]--[[9]]/[[36]] against [[21]]/[[36]], and on the held-out resonances [[5]]/[[20]] for the family and [[2]]--[[3]]/[[20]] for the network.",
  ['fsr_net_hist_min', 'fsr_net_hist_max', 'closure_total', 'closure_hist_pass', 'closure_total', 'fsr_family_hhist',
   'n_heldout_slices', 'fsr_net_hhist_min', 'fsr_net_hhist_max', 'n_heldout_slices']),
 (r"it returns a median ratio of $[[1.001]]$ for this truth.", ['inj_median_fsr']),
 (r"the histogram count falls from [[21]]/[[36]] to [[7]]--[[9]]/[[36]] while the soft-core count holds",
  ['closure_hist_pass', 'closure_total', 'fsr_net_hist_min', 'fsr_net_hist_max', 'closure_total']),
 (r"scatter the per-cell width by $[[4.3]]\%$, and once the radiation", ['seed_scatter_median_pct']),
 (r"the soft-core loss does not constrain. [[Two]] things would change the result", ['two_things']),
 (r"a flat background equal to the median of the outer $[[15]]\%$ of the data bins at each end.",
  ['hist_bkg_outer_frac_pct']),
 (r"Poisson fluctuations ([[20]] replicas), are compared with an independent simulation in the [[36]] closure cells. The median ratio is $[[1.003]]$ without final-state radiation in the truth and $[[1.001]]$ with it; [[no]] cell deviates by more than $[[5]]\%$ without it, and [[two]] $\Upsilon(1S)$ cells at $|\eta|>[[1.2]]$ do with it.",
  ['inj_n_rep', 'inj_n_cells', 'inj_median_nofsr', 'inj_median_fsr', None, 'inj_dev_threshold_pct', 'inj_ndev_fsr',
   'inj_fail_cells_eta_min']),
]
keep = [o for o in occs if chk.check_one(o)[0]['status'] != 'STALE_ANCHOR']
stale = len(occs) - len(keep)
paper = chk.collapsed
new = []
for tmpl, qs in T:
    anchor = tmpl.replace('[[', '').replace(']]', '')
    a = cpn.collapse(anchor)
    assert paper.count(a) == 1, ('anchor count %d' % paper.count(a), a[:80])
    marks, clean, i = [], '', 0
    while i < len(tmpl):
        if tmpl.startswith('[[', i):
            j = tmpl.index(']]', i)
            marks.append((len(clean), tmpl[i + 2:j]))
            clean += tmpl[i + 2:j]
            i = j + 2
        else:
            clean += tmpl[i]
            i += 1
    assert clean == anchor and len(marks) == len(qs), (len(marks), len(qs), tmpl[:50])
    for (pos, tok), qq in zip(marks, qs):
        if qq is None:          # 'no' is a word token only if the checker tokenises it; registered below if needed
            continue
        q, mode = qq if isinstance(qq, tuple) else (qq, 'auto')
        assert q in Q, q
        nth, k = 0, -1
        while True:
            k = a.find(tok, k + 1)
            nth += 1
            if k == pos:
                break
        new.append({'quantity': q, 'anchor': a, 'text': tok, 'nth': nth, 'round': mode, 'section': 'round9'})
d['occurrences'] = keep + new
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('stale dropped', stale, 'added', len(new))
