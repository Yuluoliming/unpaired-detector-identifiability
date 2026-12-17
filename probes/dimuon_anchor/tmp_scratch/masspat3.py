# -*- coding: utf-8 -*-
s=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md",encoding="utf-8").read()
for t in ["11,368","11368","2,358","2358","3.0","3.2"]:
    print(t, s.count(t))
i=s.find("11,368")
print(repr(s[i-100:i+200]) if i>=0 else "no 11,368")
i=s.find("2358")
print(repr(s[i-100:i+120]) if i>=0 else "no 2358")
