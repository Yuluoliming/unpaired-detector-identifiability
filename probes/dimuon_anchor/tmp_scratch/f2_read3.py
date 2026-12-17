# -*- coding: utf-8 -*-
lines=open('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py',encoding='utf-8').read().splitlines()
for a,b in [(150,360),(360,620)]:
    for n in range(a-1,min(b,len(lines))): print(f'{n+1:4d} {lines[n]}')
