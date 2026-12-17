from pathlib import Path
import shutil
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
shutil.copyfile(p,'C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_followup')
s=p.read_text(encoding='utf-8')
old1=r"""12 $J/\psi$ cells train in 120~s. The loss falls"""
new1=r"""12 $J/\psi$ cells train in 80~s on an RTX~4080 Laptop GPU. The loss falls"""
old2=r"""and $f_{\rm tail}=0.06$; the 12 $J/\psi$ cells train in 120~s. There is no"""
new2=r"""and $f_{\rm tail}=0.06$; the 12 $J/\psi$ cells train in 80~s on an RTX~4080 Laptop GPU. There is no"""
for old,new in [(old1,new1),(old2,new2)]:
    assert s.count(old)==1,(old,s.count(old))
    s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')
for tok in [r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table}',r'\begin{equation']:
    print(tok,s.count(tok))
