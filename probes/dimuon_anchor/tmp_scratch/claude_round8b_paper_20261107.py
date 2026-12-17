"""Round-8b follow-up after the otus_fastsim cross-check (Claude, 2026-11-07).

1. The pair-pT-binned production kernel is not used as a variant (its pT
   dependence has no established origin); Fisher ranges drop the variant point.
2. The histogram estimator is not quoted with FSR in the truth: the delivered
   fitter injects a flat sideband level and normalises the simulation to the
   data Gaussian yield (code/ml/validate_hist.py:271-277), which weights a
   radiative tail differently in simulation and data. The earlier sentence that
   called the simulation "signal-only" was wrong and is removed.
Edits paper/main.tex and docs/paper_numbers/number_map.yaml in place.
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
rep(r"""Treating final-state radiation as part of the truth moves the
histogram count to 7--9/36 (Sec.~\ref{sec:fsr}).""",
    r"""With final-state radiation in the truth the soft-core count is
29--33/36 (Sec.~\ref{sec:fsr}).""", 'closure')
rep(r"""In a full
production sample it does, through the rest of the event, and a production
kernel binned in pair $p_T$ is used as a variant.""",
    r"""A kernel taken
from a full production sample and binned in pair $p_T$ does depend on $p_T$;
the origin of that dependence is not established, and that kernel is not
used.""", 'variant')
rep(r"""Retraining the network on that truth (three
seeds) leaves the training-consistent closure at 29--33/36 but moves the
histogram closure from 21/36 to 7--9/36: the Gaussian-plus-quadratic fit absorbs
the radiative tail differently in a signal-only simulation and in data with
background, so the histogram count depends on how FSR is treated. On the
held-out resonances the soft-estimator comparison is unchanged --- family
16/20, network 14--17/20, paired pass difference $+0.05$ with McNemar $p=1.0$
--- while the histogram rows fall to 2--5/20 for the same reason.""",
    r"""Retraining the network on that truth (three
seeds) gives a soft-core closure of 29--33/36, against 30/36 for the delivered
model, and on the held-out resonances the soft-estimator comparison is
unchanged: family 16/20, network 14--17/20, paired pass difference $+0.05$ with
McNemar $p=1.0$. The histogram estimator is not quoted for this truth. It adds
to the simulated histogram a flat background level taken from the outer bins of
the data histogram and normalises the simulation to the fitted Gaussian yield of
the data, so a radiative tail in the simulation is weighted differently from the
same tail in data; a background shape fixed from the data fit, or a line shape
with a radiative tail shared by data and simulation, is needed first.""", 'fsr para')
rep(r"""stays within $1.18$--$1.23$,
and the median four are $32$--$42$ times worse.""",
    r"""stays within $1.18$--$1.23$,
and the median four are $32$--$38$ times worse.""", 'scaling')
rep(r"""and the histogram count moves from 21/36 to 7--9/36
when the radiation is moved into the truth.""",
    r"""and the histogram estimator, as built, cannot be
applied once the radiation is in the truth.""", 'discussion')
assert counts(s) == before
for bad in ('signal-only simulation', '7--9/36', '2--5/20', 'used as a variant', '32$--$42'):
    assert bad not in s, bad
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)

# ---------------- number map ----------------
chk = cpn.Checker(MAP)
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
Q, occs = d['quantities'], d['occurrences']
paper = chk.collapsed
ks = ['g2', 'r8n', 'r8nb']          # variant point r8vb dropped
L = lambda tmpl: '[' + ', '.join(tmpl % k for k in ks) + ']'
Q['a0_marg_range_hi']['expr'] = 'max(%s)' % L('q["fe_%s_marg"][0]')
Q['b_marg_range_lo']['expr'] = 'min(%s)' % L('q["fe_%s_marg"][1]')
Q['b_marg_range_hi']['expr'] = 'max(%s)' % L('q["fe_%s_marg"][1]')
Q['best4_var_lo']['expr'] = 'min(%s)' % L('q["fe_%s_best4"]')
Q['best4_var_hi']['expr'] = 'max(%s + [q["scaling_best4"]])' % L('q["fe_%s_best4"]')
Q['median4_var_lo']['expr'] = 'min(%s)' % L('q["fe_%s_median4"]')
Q['median4_var_hi']['expr'] = 'max(%s)' % L('q["fe_%s_median4"]')
for k in ('a0_marg_range_hi', 'b_marg_range_lo', 'b_marg_range_hi', 'best4_var_lo', 'best4_var_hi',
          'median4_var_lo', 'median4_var_hi'):
    Q[k]['description'] = Q[k]['description'].replace('four Fisher variants', 'three Fisher points (theta0 inflated; FSR nominal measured and inflated)')
for k in ('fe_r8vb_marg', 'fe_r8vb_best4', 'fe_r8vb_median4', 'fsr_net_hist_min', 'fsr_net_hist_max',
          'fsr_hhist_lo', 'fsr_hhist_hi', 'fsr_net_hhist_min', 'fsr_family_hhist'):
    Q.pop(k, None)

keep, stale = [], []
for o in occs:
    rec, span = chk.check_one(o)
    if rec['status'] == 'STALE_ANCHOR':
        stale.append(o)
    else:
        keep.append(o)

T = [
 (r"With final-state radiation in the truth the soft-core count is [[29]]--[[33]]/[[36]] (Sec.",
  ['fsr_net_soft_min', 'fsr_net_soft_max', 'closure_total']),
 (r"Retraining the network on that truth ([[three]] seeds) gives a soft-core closure of [[29]]--[[33]]/[[36]], against [[30]]/[[36]] for the delivered model",
  ['fsr_n_seeds', 'fsr_net_soft_min', 'fsr_net_soft_max', 'closure_total', 'closure_soft_pass', 'closure_total']),
 (r"family [[16]]/[[20]], network [[14]]--[[17]]/[[20]], paired pass difference $[[+0.05]]$ with McNemar $p=[[1.0]]$. The histogram",
  ['fsr_family_hsoft', 'n_heldout_slices', 'fsr_net_hsoft_min', 'fsr_net_hsoft_max', 'n_heldout_slices',
   'fsr_paired_delta', 'fsr_mcnemar_p']),
 (r"the optimum can change by [[one]] cell while its ratio to the floor stays within $[[1.18]]$--$[[1.23]]$, and the median [[four]] are $[[32]]$--$[[38]]$ times worse.",
  ['one_cell_change', 'best4_var_lo', 'best4_var_hi', 'best_four_cells', 'median4_var_lo', 'median4_var_hi']),
 (r"scatter the per-cell width by $[[4.3]]\%$, and the histogram estimator",
  ['seed_scatter_median_pct']),
]
chk2 = cpn.Checker.__new__(cpn.Checker)
chk2 = cpn.Checker(MAP)          # re-read the edited paper
paper = chk2.collapsed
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
    assert clean == anchor and len(marks) == len(qs)
    for (pos, tok), q in zip(marks, qs):
        assert q in Q, q
        nth, k = 0, -1
        while True:
            k = a.find(tok, k + 1)
            nth += 1
            if k == pos:
                break
        new.append({'quantity': q, 'anchor': a, 'text': tok, 'nth': nth, 'round': 'auto', 'section': 'round8b'})
occs[:] = keep + new
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('stale dropped', len(stale), sorted({o['quantity'] for o in stale}), 'added', len(new))
