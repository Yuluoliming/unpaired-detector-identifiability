
from pathlib import Path
s=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')
print('len',len(s))
for tok in [r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table}',r'\begin{equation}']:
    print(tok,s.count(tok))
import re
print('earlier',len(re.findall('earlier',s,re.I)))
