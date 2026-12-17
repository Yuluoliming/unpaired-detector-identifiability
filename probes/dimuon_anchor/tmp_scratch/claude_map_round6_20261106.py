"""Register numbers after the round-6 text fixes; best-four cell edges are sourced
from results/ml/best_subsets.json (semantic link requested in review M4/E1)."""
import re, sys, yaml
from pathlib import Path
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools')
import check_paper_numbers as cpn
MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
chk = cpn.Checker(MAP)
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
Q, occs = d['quantities'], d['occurrences']
raw = chk.raw
paper = chk.collapsed
SENT = paper[paper.index('The best four are the cells with'):]
SENT = SENT[:SENT.index('~GeV.') + 5]
assert paper.count(SENT) == 1
rs = raw.index('The best four are the cells with')
re_ = rs + len(raw[rs:].split('~GeV.')[0]) + 5
keep = []
dropped = 0
for o in occs:
    rec, span = chk.check_one(o)
    if span and rs <= span[0] < re_ and o['quantity'] != 'best_four_cells':
        dropped += 1
        continue
    keep.append(o)
occs[:] = keep
src = {'kind': 'json', 'file': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/best_subsets.json'}
names = []
for c in range(4):
    for j, (key, idx, lab) in enumerate((('abseta', 0, 'eta_lo'), ('abseta', 1, 'eta_hi'), ('apt', 0, 'pt_lo'), ('apt', 1, 'pt_hi'))):
        q = 'best4_c%d_%s' % (c, lab)
        Q[q] = {'category': 'result', 'description': 'best four-cell subset (oracle, m=4), cell %d, %s' % (c, lab),
                'source': dict(src, path=['m', '4', 'top3', 0, 'cells', c, key, idx])}
        names.append(q)
toks = list(re.finditer(r'\d+(?:\.\d+)?', SENT))
assert len(toks) == 16, [t.group() for t in toks]
for q, t in zip(names, toks):
    text = t.group()
    nth = sum(1 for k in range(t.start() + 1) if SENT.startswith(text, k))
    occs.append({'quantity': q, 'anchor': SENT, 'text': text, 'nth': nth, 'round': 'auto', 'section': 'Dependence on the anchor-cell set'})
Q['two_z_estimators'] = {'category': 'structural', 'description': 'generator median and data fit position; expository count'}
OCC = [
 ('The results apply to muon pairs whose mean muon $p_T$ is 3.5--40~GeV.', '3.5', 1, 'pt_edge_3p5'),
 ('The results apply to muon pairs whose mean muon $p_T$ is 3.5--40~GeV.', '40', 1, 'pt_edge_40'),
 ('valid for muon pairs with mean muon $p_T$ of 3.5--40~GeV', '40', 1, 'pt_edge_40'),
 ('which is the checkpoint kept: all 700 steps are run', '700', 1, 'steps'),
 ('median anchor error of $0.35\\%$ over the 19 usable cells', '19', 1, 'n_cells_usable'),
 ('of the 16 $J/\\psi$ slices, 12 are training cells and four are in-domain cells', '16', 1, 'closure_jpsi_n'),
 ('of the 16 $J/\\psi$ slices, 12 are training cells and four are in-domain cells', '12', 1, 'n_train_anchors'),
 ('of the 16 $J/\\psi$ slices, 12 are training cells and four are in-domain cells', 'four', 1, 'n_indomain_lowpt'),
 ('the median dimuon mass is $90.79$~GeV; the peak position fitted in data is $90.81$~GeV. The two are', '90.79', 1, 'z_gen_peak_gev'),
 ('the median dimuon mass is $90.79$~GeV; the peak position fitted in data is $90.81$~GeV. The two are', '90.81', 1, 'z_data_peak_gev'),
 ('the median dimuon mass is $90.79$~GeV; the peak position fitted in data is $90.81$~GeV. The two are', 'two', 1, 'two_z_estimators'),
 ('so their $0.02\\%$ agreement', '0.02', 1, 'z_peak_diff_pct'),
]
for loc, tok, nth, q in OCC:
    assert paper.count(loc) == 1, loc
    assert q in Q, q
    occs.append({'quantity': q, 'anchor': loc, 'text': tok, 'nth': nth, 'round': 'auto', 'section': 'round6'})
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('dropped', dropped, 'added', 16 + len(OCC))
