from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); s=p.read_text(encoding='utf-8')
old=r"""mean-$\log^2$ difference of $-0.000377$ with interval
$[-0.0087,+0.0066]$; the network is better in $54.1\%$ of resamples, and the"""
new=r"""mean-$\log^2$ difference of $-0.00038$ with interval
$[-0.0088,+0.0067]$; the network is better in $53.5\%$ of resamples, and the"""
assert s.count(old)==1,s.count(old)
s=s.replace(old,new,1)
old2=r"""continuous loss favours the family by $+0.107$
$[+0.009,+0.291]$."""
new2=r"""continuous loss favours the family by $+0.106$
$[+0.010,+0.290]$."""
assert s.count(old2)==1,s.count(old2)
s=s.replace(old2,new2,1)
p.write_text(s,encoding='utf-8')
for tok in [r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table',r'\begin{equation']:
    print(tok,s.count(tok))
