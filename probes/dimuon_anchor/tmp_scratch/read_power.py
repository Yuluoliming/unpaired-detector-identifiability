# -*- coding: utf-8 -*-
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md',encoding='utf-8').read().splitlines()
for i,l in enumerate(t,1):
    if '0.33' in l or '12' in l and '切片' in l or '7' in l and '切片' in l:
        for j in range(max(1,i-4),min(len(t),i+5)): print(f'{j:4d} {t[j-1]}')
        print('-'*30)
