from pathlib import Path
import re, hashlib
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
print('bytes',len(s.encode()),'chars',len(s),'lines',s.count('\n')+1)
print('sha',hashlib.sha256(s.encode()).hexdigest())
for x in [r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table',r'\begin{equation',r'\appendix',r'\begin{thebibliography}',r'\bibitem',r'\subsection{']:
    print(repr(x),s.count(x))
print('\nSECTIONS:')
for m in re.finditer(r'\\(?:section|subsection)\{([^}]*)\}',s):
    line=s[:m.start()].count('\n')+1
    print(line, m.group(0)[:100])
print('\nLABELS:')
for m in re.finditer(r'\\label\{([^}]*)\}',s):
    line=s[:m.start()].count('\n')+1
    print(line, m.group(1))
print('\nTABLES/FIGS:')
for m in re.finditer(r'\\begin\{(table\*?|figure\*?)\}',s):
    line=s[:m.start()].count('\n')+1
    print(line,m.group(0))
print('\nEQUATIONS:')
for m in re.finditer(r'\\begin\{equation\}',s):
    print(s[:m.start()].count('\n')+1)
