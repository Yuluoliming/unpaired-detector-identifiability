import re, sys, yaml
from pathlib import Path
MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
paper = re.sub(r'\s+', ' ', Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')).strip()
d['quantities']['two_degenerate_terms'] = {'category': 'structural', 'description': 'a0 and the common scale; expository count'}
OCC = [
 ('dependence of $a_0$ separates the two, and', 'two', 1, 'two_degenerate_terms'),
 ('(median width residual $0.47\\%$ against $4.1\\%$)', '0.47', 1, 'res_net_train_pct'),
 ('(median width residual $0.47\\%$ against $4.1\\%$)', '4.1', 1, 'res_family_train_pct'),
 ('assumed form $a_0(1+s\\eta^2)$, which misses the 12 training cells by a median $4.1\\%$', '1', 1, 'formula_one'),
 ('assumed form $a_0(1+s\\eta^2)$, which misses the 12 training cells by a median $4.1\\%$', '12', 1, 'n_train_anchors'),
 ('assumed form $a_0(1+s\\eta^2)$, which misses the 12 training cells by a median $4.1\\%$', '4.1', 1, 'res_family_train_pct'),
 ('constant term and $\\sigma_c<0.64\\%$', '0.64', 1, 'cm_bound_pct'),
 ('the network fits its own 12 training cells', '12', 1, 'n_train_anchors'),
 ('(median absolute width residual $0.47\\%$, against', '0.47', 1, 'res_net_train_pct'),
 ('while the family misses them by a median $4.1\\%$', '4.1', 1, 'res_family_train_pct'),
]
for loc, tok, nth, q in OCC:
    assert paper.count(loc) == 1, loc
    assert q in d['quantities'], q
    d['occurrences'].append({'quantity': q, 'anchor': loc, 'text': tok, 'nth': nth, 'round': 'auto', 'section': 'round5 follow-up'})
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('ok')
