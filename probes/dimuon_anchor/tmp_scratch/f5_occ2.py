import re
lines=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read().splitlines()
pat=re.compile(r'(?<![\d,.])(12|13|14|15|16|19|20|36)(?![\d,.]|\{,\})')
for i,l in enumerate(lines,1):
    if l.lstrip().startswith('%'): continue
    ms=pat.findall(l)
    if ms:
        print(f'{i}\t{",".join(ms)}\t{l.strip()[:180]}')
