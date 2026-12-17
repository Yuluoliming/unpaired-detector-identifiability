# -*- coding: utf-8 -*-
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/DIMUON_ANCHOR_RELEASE_FIXES_FOR_DEEPSEEK_2026-11-06.md'
t=open(p,encoding='utf-8').read().splitlines()
for n in range(70,len(t)): print(f'{n+1:4d} {t[n]}')
