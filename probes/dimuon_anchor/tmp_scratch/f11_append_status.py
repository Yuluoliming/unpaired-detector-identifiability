import pathlib
p=pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND4_FIX_STATUS_2026-11-05.md')
t=p.read_text(encoding='utf-8')
assert '## F11' not in t
assert t.endswith('\n')
p.write_text(t + "\n## F11 -- compilation\n\nStatus: DONE. Two pdflatex passes in paper/; both exit 0.\n\n- Pass 1: exit 0. Pass 2: exit 0. Command: pdflatex -interaction=nonstopmode -halt-on-error main.tex.\n- Output: paper/main.pdf, 13 pages, 1,170,983 bytes, sha256 738d2f20ac3825c71d72975eec7ef0e8464a26ac4d436a858494e08aab5d2f06.\n- Log check: no undefined references or citations (grep for undefined/Citation returned 0). The only warnings are 14 underfull hbox warnings; no overfull boxes.\n- paper/main.tex unchanged by compilation: 71,728 bytes, sha256 9220da55f84417d4c53e7d5d4c86e1ac1d7ff41457a37d6a5842d99e1a9115c2.\n", encoding='utf-8', newline='')
print(len(p.read_text(encoding='utf-8').splitlines()))