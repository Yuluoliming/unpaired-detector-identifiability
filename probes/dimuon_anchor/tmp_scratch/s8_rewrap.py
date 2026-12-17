
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
reps=[
(r"""$0.0074$.
The training-consistent closure is 30/36; the histogram-to-histogram reading
is lower and moves with the tail budget and the seed set, so it is reported as an""",
 r"""$0.0074$. The training-consistent closure is 30/36; the histogram-to-histogram
reading is lower and moves with the tail budget and the seed set, so it is
reported as an"""),
(r"""$20{,}574$-parameter network are statistically indistinguishable; a $14.4\times$ family advantage
comes from scoring the network with a different estimator. We checked whether summarising each cell by its width hides a shape""",
 r"""$20{,}574$-parameter network are statistically indistinguishable; a
$14.4\times$ family advantage comes from scoring the network with a different
estimator. We checked whether summarising each cell by its width hides a shape"""),
(r"""the estimator alone produces a $+0.118$ slope on the 12 training cells. In a
full-chain injection the recovered
$\sigma_\phi$ does not track the injected value over a factor of ten while the""",
 r"""the estimator alone produces a $+0.118$ slope on the 12 training cells. In a
full-chain injection the recovered $\sigma_\phi$ does not track the injected value
over a factor of ten while the"""),
(r"""$p=1.0$. The $14.4\times$ family advantage and $p=0.025$ come from scoring the
network with the delivered histogram estimator, which is not the estimator used
to fit the family. The family's histogram row
is 15/20 (mean $\log^2$ $0.0080$), so its pass count is not a soft-estimator""",
 r"""$p=1.0$. The $14.4\times$ family advantage and $p=0.025$ come from scoring the
network with the delivered histogram estimator, which is not the estimator used
to fit the family. The family's histogram row is 15/20
(mean $\log^2$ $0.0080$), so its pass count is not a soft-estimator"""),
(r"""position lies $2.1$, $2.3$ or $6.0$~MeV below the data's depending on the
estimator (Gaussian mean of the full histogram, double-Gaussian, or histogram
bin vertex). On the
same estimator (a 1~MeV histogram of the $J/\psi$ window) the raw model FWHM is""",
 r"""position lies $2.1$, $2.3$ or $6.0$~MeV below the data's depending on the
estimator (Gaussian mean of the full histogram, double-Gaussian, or histogram
bin vertex). On the same estimator (a 1~MeV histogram of the $J/\psi$ window)
the raw model FWHM is"""),
(r"""estimator therefore accounts for most of the quoted $+0.124$. A
common-estimator rerun of the two truth ensembles has not been done. What""",
 r"""estimator therefore accounts for most of the quoted $+0.124$. A common-estimator
rerun of the two truth ensembles has not been done. What"""),
(r"""narrower, the opposite of the $1.9$--$3.2$ ratio that comes from comparing a total
width containing $\Gamma_Z$ with a Gaussian component that did not. The delivered model keeps the""",
 r"""narrower, the opposite of the $1.9$--$3.2$ ratio that comes from comparing a total
width containing $\Gamma_Z$ with a Gaussian component that did not. The delivered
model keeps the"""),
]
for i,(old,new) in enumerate(reps,1):
    c=s.count(old)
    assert c==1,(i,c,old[:50])
    s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
