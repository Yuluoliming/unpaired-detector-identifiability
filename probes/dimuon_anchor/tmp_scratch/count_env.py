s=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
for tok in [r'\begin{table', r'\begin{table}', r'\begin{table*}', r'\section{', r'\begin{figure', r'\begin{equation']:
 print(repr(tok), s.count(tok))
