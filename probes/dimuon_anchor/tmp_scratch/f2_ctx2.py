# -*- coding: utf-8 -*-
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CHECK_75p4MeV_2026-11-04.md',encoding='utf-8').read().splitlines()
for n in range(110,175): print(f'{n+1:4d} {t[n]}')
print('='*40)
t2=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md',encoding='utf-8').read().splitlines()
for n in range(160,185): print(f'{n+1:4d} {t2[n]}')
