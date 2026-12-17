from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); s=p.read_text(encoding='utf-8')
old=r"""Rerunning the closure on the delivered checkpoint reproduces all 554
recorded values exactly"""
new=r"""Rerunning the closure on the delivered checkpoint reproduces all 526
recorded values exactly"""
assert s.count(old)==1,s.count(old)
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')
for tok in [r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table',r'\begin{equation']:
    print(tok,s.count(tok))
print('bytes',len(s.encode()))
