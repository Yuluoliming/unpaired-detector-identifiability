# -*- coding: utf-8 -*-
s=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/AUDIT_THIRD_ROUND_2026-11-04.md",encoding="utf-8").read()
for p in ["7.6","1.47","1.5","injection"]:
    i=s.find(p)
    if i>=0: print("==",p); print(s[max(0,i-600):i+900])
