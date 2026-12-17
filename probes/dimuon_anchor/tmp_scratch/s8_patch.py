
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
reps=[
(r"""$0.0074$. The earlier $14.4\times$ family advantage was an estimator artefact.
The training-consistent""",
 r"""$0.0074$.
The training-consistent"""),
(r"""network are statistically indistinguishable; the earlier
$14.4\times$ family advantage came from scoring the network with a different
estimator.""",
 r"""network are statistically indistinguishable; a $14.4\times$ family advantage
comes from scoring the network with a different estimator."""),
(r"""the estimator alone produces a $+0.118$ slope on the 12 training cells, so the
earlier $3.5\sigma$ reading is withdrawn. In a full-chain injection""",
 r"""the estimator alone produces a $+0.118$ slope on the 12 training cells. In a
full-chain injection"""),
(r"""$p=1.0$. The earlier $14.4\times$ family advantage and $p=0.025$ came from
scoring the network with the delivered histogram estimator, which is not the
estimator used to fit the family, and are withdrawn.""",
 r"""$p=1.0$. The $14.4\times$ family advantage and $p=0.025$ come from scoring the
network with the delivered histogram estimator, which is not the estimator used
to fit the family."""),
(r"""bin vertex); the earlier $3.8$~MeV is not reproduced by any of the three. On the""",
 r"""bin vertex). On the"""),
(r"""estimator therefore accounts for most of the quoted $+0.124$, and the earlier
$3.5\sigma$ reading is withdrawn. A
common-estimator rerun""",
 r"""estimator therefore accounts for most of the quoted $+0.124$. A
common-estimator rerun"""),
(r"""systematic carried. An earlier statement that the prior width
was $66\%$ larger than an independent anchor value came from comparing it with
the free-width Voigt value of 807~MeV, which is not an independent resolution
measurement; that comparison is withdrawn.""",
 r"""systematic carried. Comparing the prior width with the free-width Voigt value of
807~MeV gives a $66\%$ excess, but that value is not an independent resolution
measurement."""),
(r"""narrower, the opposite of the earlier $1.9$--$3.2$ claim, which compared a total
width containing $\Gamma_Z$ with a Gaussian component that did not.""",
 r"""narrower, the opposite of the $1.9$--$3.2$ ratio that comes from comparing a total
width containing $\Gamma_Z$ with a Gaussian component that did not."""),
(r"""on the reconstructed truth it measures the projection, not the detector. The
earlier $12\%$-of-$\sigma_\phi$ and $11.9\%$ statements are withdrawn. A
full-chain injection""",
 r"""on the reconstructed truth it measures the projection, not the detector. A
full-chain injection"""),
]
for i,(old,new) in enumerate(reps,1):
    c=s.count(old)
    assert c==1, (i,c,old[:60])
    s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok',len(reps))
