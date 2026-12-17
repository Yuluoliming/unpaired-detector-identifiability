import hashlib, pathlib
p=pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); t=p.read_text(encoding='utf-8')
print(len(t.encode()), hashlib.sha256(t.encode()).hexdigest())
for tok in [r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation']:
    print(tok, t.count(tok))
