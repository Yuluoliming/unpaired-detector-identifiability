# -*- coding: utf-8 -*-
s=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md",encoding="utf-8").read()
i=s.find("2,358")
open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/ctxmass.txt","w",encoding="utf-8").write(s[max(0,i-200):i+120])
print("ok")
