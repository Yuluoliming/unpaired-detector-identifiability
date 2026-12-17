
import re
from pathlib import Path

c = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/check_numbers.py")
t = c.read_text(encoding="utf-8")
old_doc = t[:t.index('"""', t.index('"""') + 3) + 3]
new_doc = ('"""Check paper numbers against docs/paper_numbers/number_map.yaml.\n'
 '\n'
 'Copied from dimuon_anchor/code/tools/check_paper_numbers.py\n'
 '  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py)\n'
 '  source sha256: f752f4ed51df567d709a4462bb05770989a45848cb829103257b7e5ec62151ba\n'
 'Path handling is parameterised for this repository; the checking logic is unchanged.\n'
 '\n'
 'The map has two blocks:\n'
 '  quantities: id -> {category, description, source, expr, ...}\n'
 '  occurrences: list of {quantity, anchor, text, nth, round, section}\n'
 '\n'
 'Anchors are literal substrings of the checked LaTeX file after whitespace collapse.\n'
 'The checker recomputes each quantity from its declared source (or expression),\n'
 'locates every occurrence, and compares the printed token to the computed value.\n'
 'It also checks coverage of every occurrence extracted by extract_paper_numbers.\n'
 '\n'
 'Exit 1 if any MISMATCH, STALE_ANCHOR or SOURCE_ERROR is present.\n'
 '"""')
t = new_doc + t[len(old_doc):]
c.write_text(t, encoding="utf-8")
print("checker docstring fixed")

e = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/extract_paper_numbers.py")
s = e.read_text(encoding="utf-8")
marker = '"""Extract numeric tokens from the paper source.'
assert s.startswith('"""'), s[:60]
end = s.index('"""', 3) + 3
note = ('\n\nCopied from dimuon_anchor/code/tools/extract_paper_numbers.py\n'
 '  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/extract_paper_numbers.py)\n'
 '  source sha256: e427bed34e0988ffec06d8152bd1dee5b5e3bfe590d492c9b8b543c39310bff7\n'
 'Path handling is parameterised for this repository; the extraction logic is unchanged.')
s = s[:end - 3] + note + "\n" + s[end - 3:]
e.write_text(s, encoding="utf-8")
print("extractor docstring patched")
print(s[:400])
