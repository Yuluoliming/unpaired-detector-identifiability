
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
t=p.read_text(encoding='utf-8')
old=r"""Forty training seeds, identical except for the
seed, span 16--28/36 with a median of 20; their per-cell covariance is available
only for the 16 cells with $p_T<40$~GeV, the per-cell seed scatter has a median
of $4.3\%$ (about thirteen times the quoted per-cell error), and one common mode
carries $89\%$ of the seed variance."""
new=r"""Forty training seeds, identical except for the seed, span 16--28/36 with a
median of 20. In the 16-cell training domain the per-cell seed scatter has a
median of $4.3\%$ (about thirteen times the quoted per-cell error), and one
common mode carries $78\%$ of the seed correlation ($89\%$ of the seed
covariance). Adding the three usable $40$--$200$~GeV extrapolation cells gives a
$19\times19$ covariance; its leading mode carries $69\%$ of the seed correlation,
and the extrapolation cells scatter by $10$--$19\%$. The fourth high-$p_T$ cell
has no $J/\psi$ peak ($n=11{,}368$; only 2,358 counts between 3.0 and 3.2~GeV),
so a $20\times20$ covariance is not available."""
print('count',t.count(old))
assert t.count(old)==1
p.write_text(t.replace(old,new),encoding='utf-8')
print('len',len(p.read_text(encoding='utf-8')))
