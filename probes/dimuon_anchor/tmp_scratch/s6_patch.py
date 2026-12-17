from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
old1='Per cell, the data FWHM$/2.355$ is $0.965$ of the fitted Gaussian\nsigma (median over 19 cells), so the global excess is not a per-cell\nFWHM-versus-sigma mismatch; it is the yield mixture and the tails. The two'
new1='Per cell, the data FWHM$/2.355$ is $0.965$ of the fitted Gaussian\nsigma (median over 19 cells), so within a cell the two width definitions\nagree and the global difference comes from the choice of data-side estimator.\nThe two'
assert s.count(old1)==1, ('old1',s.count(old1))
s=s.replace(old1,new1,1)
old2='Tightening\nthe cap changes the offset against the background-subtracted data width from\n$+27.8\\%$ to $+11.1\\%$ without the mean bound. The residual after tightening is\nnot the cap and is not identified here.'
new2='Tightening\nthe cap reduces the offset against the background-subtracted width; the residual\nafter tightening is not the cap and is not identified here.'
assert s.count(old2)==1, ('old2',s.count(old2))
s=s.replace(old2,new2,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
