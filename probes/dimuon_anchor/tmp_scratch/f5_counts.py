import re
lines=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read().splitlines()
pat=re.compile(r'(?<!\d)(12|13|14|15|16|19|20|24|35|36)(?!\d)')
for i,l in enumerate(lines,1):
    if l.lstrip().startswith('%'): continue
    if pat.search(l):
        print(f'{i}: {l.strip()[:210]}')
