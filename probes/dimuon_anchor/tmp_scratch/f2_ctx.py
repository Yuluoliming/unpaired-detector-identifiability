# -*- coding: utf-8 -*-
import re
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md',encoding='utf-8').read()
for key in ['11,368','2,358']:
    i=t.find(key)
    print('='*30,key)
    print(t[max(0,i-3000):i+2500])
