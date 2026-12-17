"""Layout fixes for Appendix A (Claude, 2026-11-05).

1. The appendix header was orphaned above the bibliography because the table* floated
   to the next page. The appendix now switches to one-column mode (revtex
   \\onecolumngrid), has an introductory sentence, and uses a full-width table [h].
2. sigma_err is printed with two decimals (one decimal showed 0.0).
3. The unusable cell shows --- instead of its failed-fit values; the role "usable"
   becomes "Fisher only"; minus signs are typeset in math mode.
4. The number-map occurrences for the table are rebuilt row by row.
Run from the repository root.
"""
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools')
import check_paper_numbers as cpn  # noqa: E402

P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
MAP = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
s = P.read_text(encoding='utf-8')
spec = yaml.safe_load(MAP.read_text(encoding='utf-8'))
chk = cpn.Checker(MAP)

a = s.index('\\appendix')
b = s.index('\\end{table*}', a) + len('\\end{table*}')
block = s[a:b]
rows = [l for l in block.splitlines() if l.count('&') == 6 and l.rstrip().endswith('\\\\') and '$|\\eta|$' not in l]
assert len(rows) == 20, len(rows)
rows = [r.strip() for r in rows]

old_occ = [o for o in spec['occurrences'] if o.get('section') == 'Anchor table']
keep_occ = [o for o in spec['occurrences'] if o.get('section') != 'Anchor table']


def field_spans(row):
    spans, start = [], 0
    for i, ch in enumerate(row):
        if ch == '&':
            spans.append((start, i))
            start = i + 1
    spans.append((start, len(row)))
    return spans


def locate(anchor, text, nth):
    pos, st = -1, 0
    for _ in range(nth):
        pos = anchor.find(text, st)
        if pos < 0:
            raise RuntimeError('token not found %r in %r' % (text, anchor))
        st = pos + 1
    return pos


# map each old occurrence to (row index, field index, offset inside the stripped field)
CAP_OLD = 'and is listed for completeness.}'
CAP_ADD = ' Roles follow Table~\\ref{tab:cells}: training cells enter the loss, in-domain cells only the closure, and Fisher-only cells only the Fisher analysis.'
cap_occ = [o for o in old_occ if o['anchor'].startswith('\\caption{')]
old_occ = [o for o in old_occ if not o['anchor'].startswith('\\caption{')]
for o in cap_occ:
    assert o['anchor'].endswith(CAP_OLD), o['anchor'][-60:]
    assert not re.search(r'\d', CAP_ADD)
    o['anchor'] = o['anchor'][:-1] + CAP_ADD + '}'
mapped = []
for o in old_occ:
    anc = cpn.collapse(o['anchor'])
    ri = [i for i, r in enumerate(rows) if cpn.collapse(r) == anc]
    assert len(ri) == 1, anc
    ri = ri[0]
    p = locate(anc, o['text'], int(o.get('nth', 1)))
    for fi, (x, y) in enumerate(field_spans(anc)):
        if x <= p < y:
            fld = anc[x:y]
            off = p - x - (len(fld) - len(fld.lstrip()))
            mapped.append((ri, fi, off, o))
            break
    else:
        raise RuntimeError('field not found')

ROLE = {'usable': 'Fisher only'}
new_rows = []
for i, r in enumerate(rows):
    f = [x.strip() for x in r[:-2].split('&')]
    role = ROLE.get(f[6], f[6])
    unusable = f[6] == 'unusable'
    errq = [o['quantity'] for (ri, fi, off, o) in mapped if ri == i and fi == 4]
    if unusable:
        f3, f4, f5 = '---', '---', '---'
    else:
        assert len(errq) == 1, (i, errq)
        f3 = f[3]
        f4 = '%.2f' % float(chk.q(errq[0]))
        f5 = '$%s$' % f[5]
    new_rows.append(' & '.join([f[0], f[1], f[2], f3, f4, f5, role]) + ' \\\\')

new_occ = []
for (ri, fi, off, o) in mapped:
    if new_rows[ri].endswith('unusable \\\\') and fi in (3, 4, 5):
        continue
    row = cpn.collapse(new_rows[ri])
    x, y = field_spans(row)[fi]
    fld = row[x:y]
    lead = len(fld) - len(fld.lstrip())
    text = o['text']
    if fi == 4:
        text = fld.strip()
        off = 0
    if fi == 5:
        off += 1  # inside $...$
    p = x + lead + off
    if row[p:p + len(text)] != text:
        raise RuntimeError('mismatch row %d field %d: %r vs %r' % (ri, fi, row[p:p + len(text)], text))
    nth = sum(1 for k in range(p + 1) if row.startswith(text, k))
    n = dict(o)
    n.update(anchor=row, text=text, nth=nth)
    new_occ.append(n)

new_block = block
for r, nr in zip(rows, new_rows):
    assert new_block.count(r) == 1
    new_block = new_block.replace(r, nr)
old_head = """\\appendix
\\section{Anchor table}
\\label{app:anchors}
"""
assert new_block.replace('\r\n', '\n').startswith(old_head), new_block[:80]
new_block = new_block.replace('\r\n', '\n')
new_block = new_block.replace(old_head, """\\clearpage
\\appendix
\\onecolumngrid
\\section{Anchor table}
\\label{app:anchors}

Table~\\ref{tab:anchors} lists the per-cell $J/\\psi$ anchor fits on which the
training loss (Sec.~\\ref{sec:setup}) and the Fisher analysis
(Sec.~\\ref{sec:fisher}) are built.
""", 1)
assert new_block.count('\\begin{table*}[t]') == 1 and new_block.count('\\end{table*}') == 1
new_block = new_block.replace('\\begin{table*}[t]', '\\begin{table}[h]').replace('\\end{table*}', '\\end{table}\n\\twocolumngrid')
cap_old = 'and is listed for completeness.}'
assert new_block.count(cap_old) == 1
new_block = new_block.replace(cap_old, cap_old[:-1] + CAP_ADD + '}')

s_new = s.replace('\r\n', '\n')
blk = block.replace('\r\n', '\n')
assert s_new.count(blk) == 1
s_new = s_new.replace(blk, new_block)


def counts(t):
    return [t.count(k) for k in ('\\section{', '\\end{document}', '\\begin{figure', '\\begin{table', '\\begin{equation')]


assert counts(s_new) == counts(s.replace('\r\n', '\n')), (counts(s), counts(s_new))
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s_new)
spec['occurrences'] = keep_occ + cap_occ + new_occ
MAP.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
print('OK rows', len(new_rows), 'row occurrences', len(old_occ), '->', len(new_occ), 'caption occurrences', len(cap_occ))
for r in new_rows:
    print(r)
