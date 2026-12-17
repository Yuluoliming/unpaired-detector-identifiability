
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
reps=[
(r"""reported as an
instrument count rather than a result. The response reaches $96\%$,
$94\%$ and $98\%$""",
 r"""reported as an instrument count rather than a result. The response reaches
$96\%$, $94\%$ and $98\%$"""),
(r"""bin vertex). On the same estimator (a 1~MeV histogram of the $J/\psi$ window)
the raw model FWHM is
$68.6$~MeV""",
 r"""bin vertex). On the same estimator (a 1~MeV histogram of the $J/\psi$ window)
the raw model FWHM is $68.6$~MeV"""),
(r"""A common-estimator
rerun of the two truth ensembles has not been done. What
survives is the aggregate:""",
 r"""A common-estimator
rerun of the two truth ensembles has not been done. What survives is the
aggregate:"""),
(r"""The delivered
model keeps the
no-$Z$ arm""",
 r"""The delivered
model keeps the no-$Z$ arm"""),
]
for i,(old,new) in enumerate(reps,1):
    c=s.count(old); assert c==1,(i,c); s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
