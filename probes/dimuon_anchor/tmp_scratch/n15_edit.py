from pathlib import Path

cv = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md')
s = cv.read_text(encoding='utf-8')
anchor = 'paper/main.tex win. Every value cites the artifact that produces it.'
assert s.count(anchor) == 1, s.count(anchor)
sentence = ('Every number in paper/main.tex is mapped in docs/paper_numbers/number_map.yaml; '
            'run `py -3.10 code/tools/check_paper_numbers.py` after any paper edit.')
s = s.replace(anchor, anchor + '\n\n' + sentence, 1)
cv.write_text(s, encoding='utf-8')

p = Path('PROTOCOL.md')
t = p.read_text(encoding='utf-8')
head = '| minimum data entries for the high-$p_T$ closure | 2026-11-04 | 20,000 entries skipped all 40--200 GeV cells; 5,000 admits three of four; the fourth has no $J/\\psi$ peak |'
# use a shorter, exact suffix to avoid backslash ambiguity
head = '| minimum data entries for the high-$p_T$ closure | 2026-11-04 |'
assert t.count(head) == 1, t.count(head)
idx = t.index(head)
end = t.index('\n', idx)
insert_at = end
block = '''

## 3. Paper number check

Every number in `paper/main.tex` is mapped in `docs/paper_numbers/number_map.yaml`. After any edit to the paper, run

```bash
py -3.10 code/tools/check_paper_numbers.py
```

Exit code 0 means no MISMATCH, STALE_ANCHOR or SOURCE_ERROR. Exit code 1 means at least one of those three is present; UNMAPPED and UNSOURCED are warnings and do not change the exit code. The checker compares each registered occurrence against its artifact or expression; the map is the provenance authority, not this protocol.
'''
t = t[:insert_at] + block + t[insert_at:]
# renumber existing sections after the insertion
for old, new in [('## 3. Acceptance criteria', '## 4. Acceptance criteria'),
                 ('## 4. Reproduction', '## 5. Reproduction'),
                 ('## 5. Known deviations', '## 6. Known deviations')]:
    assert t.count(old) == 1, (old, t.count(old))
    t = t.replace(old, new, 1)
p.write_text(t, encoding='utf-8')
print('CV bytes', len(s), 'PROTOCOL bytes', len(t))
