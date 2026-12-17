# -*- coding: utf-8 -*-
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/DIMUON_ANCHOR_RELEASE_FIXES_FOR_DEEPSEEK_2026-11-06.md'
t=open(p,encoding='utf-8').read().splitlines()
for i,l in enumerate(t,1):
    if any(k in l for k in ('## F2','## F3','## F4','## F6','## F7','## 4.','### F2','### F3','### F4','### F6','### F7')):
        print(i,l)
print('LINES',len(t))
