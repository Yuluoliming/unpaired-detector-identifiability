from pathlib import Path
s=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')
for tok in ['\\begin{figure','\\begin{table','\\begin{figure*}','\\begin{table*}','\\section{','\\end{document}','\\begin{equation}']:
    print(repr(tok), s.count(tok))
