from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
old='agree and the global difference comes from the choice of data-side estimator.\nThe two\ndata-side estimators'
new='agree and the global difference comes from the choice of data-side estimator.\nThe two data-side estimators'
assert s.count(old)==1, s.count(old)
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
