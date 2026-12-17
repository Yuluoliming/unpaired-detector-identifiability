# -*- coding: utf-8 -*-
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/DIMUON_ANCHOR_RELEASE_FIXES_FOR_DEEPSEEK_2026-11-06.md',encoding='utf-8').read()
i=t.find('## F2')
if i<0: i=t.find('F2')
j=t.find('## F3', i)
print(t[i:j])
