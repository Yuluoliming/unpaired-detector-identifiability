import re
t=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
for k in ['calibration-level posterior','parameter of known size','cell_sets','information spectrum','same 12 $J/\\psi$ anchors']:
 print(k, t.count(k))
print('sections', t.count('\\section{'), 'fig',t.count('\\begin{figure'),'tab',t.count('\\begin{table'),'eq',t.count('\\begin{equation'))
