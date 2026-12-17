"""Round-8b touch-up: drop the inserted soft-count sentence in the closure
paragraph (it does not support 'therefore'); re-register the two occurrences
whose anchors the 8b edits cut (ten_percent_band, two_things)."""
import re, sys, yaml
from pathlib import Path
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools')
import check_paper_numbers as cpn
P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
s = P.read_text(encoding='utf-8')
pat = r' With final-state radiation in the truth the soft-core count is\s+29--33/36 \(Sec.~\\ref\{sec:fsr\}\)\.'
m = list(re.finditer(pat, s)); assert len(m) == 1
s = s[:m[0].start()] + s[m[0].end():]
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh: fh.write(s)
chk = cpn.Checker(MAP)
d = yaml.safe_load(MAP.read_text(encoding='utf-8'))
occs = d['occurrences']
keep = [o for o in occs if chk.check_one(o)[0]['status'] != 'STALE_ANCHOR']
print('stale', len(occs) - len(keep))
for a, tok, q in (('fluctuation of the $10\\%$ boundary. The count is therefore a', '10', 'ten_percent_band'),
                  ('applied once the radiation is in the truth. Two things would change the result', 'Two', 'two_things')):
    a = cpn.collapse(a); assert chk.collapsed.count(a) == 1, a
    keep.append({'quantity': q, 'anchor': a, 'text': tok, 'nth': 1, 'round': 'auto', 'section': 'round8b'})
d['occurrences'] = keep
MAP.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
